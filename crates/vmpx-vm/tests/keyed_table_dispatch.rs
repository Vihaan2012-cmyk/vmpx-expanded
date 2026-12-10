//! Keyed table-indexed dispatch decode (VMProtect protecting itself): the table
//! entry is transformed with the rolling key before it updates the handler,
//! unlike the keyless table dispatch. Validates the new `TableIndexedDispatch.keyed`
//! decode path end to end against a synthetic PE.
use vmpx_pe::{PeImage, Va};
use vmpx_vm::{
    BitWidth, BytecodeDirection, KeyOperation, KeyedTransformCodec, RelativeDispatchCodec,
    RelativeDispatchState, TableIndexedDispatch, TransformChain,
};

const IMAGE_BASE: u64 = 0x1_0000;
const TEXT_RVA: u32 = 0x1000;
const TABLE_RVA: u32 = 0x1100;
const CODE_OFFSET: usize = 0x200;
const TABLE_VA: u64 = IMAGE_BASE + TABLE_RVA as u64;
const BYTECODE_RVA: u32 = 0x1140;
const BYTECODE_VA: u64 = IMAGE_BASE + BYTECODE_RVA as u64;

fn pe64(table: &[i32], bytecode: &[u8]) -> Vec<u8> {
    let mut data = vec![0_u8; 0x400];
    data[0..2].copy_from_slice(&0x5A4D_u16.to_le_bytes());
    data[0x3C..0x40].copy_from_slice(&(0x80_u32).to_le_bytes());
    data[0x80..0x84].copy_from_slice(&0x0000_4550_u32.to_le_bytes());
    let coff = 0x84;
    data[coff..coff + 2].copy_from_slice(&(0x8664_u16).to_le_bytes());
    data[coff + 2..coff + 4].copy_from_slice(&(1_u16).to_le_bytes());
    data[coff + 16..coff + 18].copy_from_slice(&(0xF0_u16).to_le_bytes());
    data[coff + 18..coff + 20].copy_from_slice(&(0x2022_u16).to_le_bytes());
    let optional = coff + 20;
    data[optional..optional + 2].copy_from_slice(&0x20B_u16.to_le_bytes());
    data[optional + 16..optional + 20].copy_from_slice(&TEXT_RVA.to_le_bytes());
    data[optional + 20..optional + 24].copy_from_slice(&TEXT_RVA.to_le_bytes());
    data[optional + 24..optional + 32].copy_from_slice(&IMAGE_BASE.to_le_bytes());
    data[optional + 32..optional + 36].copy_from_slice(&(0x1000_u32).to_le_bytes());
    data[optional + 36..optional + 40].copy_from_slice(&(0x200_u32).to_le_bytes());
    data[optional + 56..optional + 60].copy_from_slice(&(0x2000_u32).to_le_bytes());
    data[optional + 60..optional + 64].copy_from_slice(&(0x200_u32).to_le_bytes());
    data[optional + 68..optional + 70].copy_from_slice(&(3_u16).to_le_bytes());
    data[optional + 108..optional + 112].copy_from_slice(&(16_u32).to_le_bytes());
    let section = optional + 0xF0;
    data[section..section + 5].copy_from_slice(b".text");
    data[section + 8..section + 12].copy_from_slice(&(0x200_u32).to_le_bytes());
    data[section + 12..section + 16].copy_from_slice(&TEXT_RVA.to_le_bytes());
    data[section + 16..section + 20].copy_from_slice(&(0x200_u32).to_le_bytes());
    data[section + 20..section + 24].copy_from_slice(&(0x200_u32).to_le_bytes());
    data[section + 36..section + 40].copy_from_slice(&(0x6000_0020_u32).to_le_bytes());
    for (index, entry) in table.iter().enumerate() {
        let at = CODE_OFFSET + (TABLE_RVA - TEXT_RVA) as usize + index * 4;
        data[at..at + 4].copy_from_slice(&entry.to_le_bytes());
    }
    let at = CODE_OFFSET + (BYTECODE_RVA - TEXT_RVA) as usize;
    data[at..at + bytecode.len()].copy_from_slice(bytecode);
    data
}

fn keyed_codec(width: BitWidth) -> RelativeDispatchCodec {
    RelativeDispatchCodec {
        // the inline displacement codec is unused for a table dispatch.
        displacement: KeyedTransformCodec {
            width,
            input_key_operation: None,
            input_key_on_left: false,
            transforms: TransformChain { transforms: vec![] },
            update_key_operation: None,
        },
        table: Some(TableIndexedDispatch {
            opcode_width: BitWidth::W8,
            entry_width: BitWidth::W32,
            stride: 4,
            table_base: Some(Va(TABLE_VA)),
            // the entry is XOR-decoded with the rolling key before it is used.
            keyed: Some(KeyedTransformCodec {
                width: BitWidth::W32,
                input_key_operation: Some(KeyOperation::Xor),
                input_key_on_left: false,
                transforms: TransformChain { transforms: vec![] },
                update_key_operation: None,
            }),
            keyed_opcode: None,
        }),
    }
}

#[test]
fn keyed_table_entry_is_decoded_with_the_rolling_key() {
    let key: u32 = 0x1234_5678;
    let delta: i32 = 0x40; // handler = TABLE_VA + 0x40
    let encoded = (delta as u32) ^ key; // table stores the encoded entry
    let pe_bytes = pe64(&[encoded as i32], &[0]); // opcode 0 -> entry 0
    let pe = PeImage::parse(&pe_bytes).expect("synthetic PE parses");
    let codec = keyed_codec(BitWidth::W32);
    let state = RelativeDispatchState {
        vip: Va(BYTECODE_VA),
        rolling_key: u64::from(key),
        handler: Va(TABLE_VA),
    };
    let decoded = codec
        .decode_direction(&pe, state, BytecodeDirection::Ascending)
        .expect("keyed-table dispatch decodes");
    assert_eq!(decoded.displacement, u64::from(delta as u32), "entry XOR-decoded");
    assert_eq!(decoded.signed_displacement, i64::from(delta));
    assert_eq!(decoded.state_after.handler, Va(TABLE_VA + delta as u64));
}

#[test]
fn keyless_table_still_reads_the_raw_entry() {
    // With keyed = None the entry is used raw (no key transform) -- the behaviour
    // this feature must not change.
    let delta: i32 = 0x20;
    let pe_bytes = pe64(&[delta], &[0]);
    let pe = PeImage::parse(&pe_bytes).expect("synthetic PE parses");
    let mut codec = keyed_codec(BitWidth::W32);
    if let Some(table) = codec.table.as_mut() {
        table.keyed = None;
    }
    let state = RelativeDispatchState {
        vip: Va(BYTECODE_VA),
        rolling_key: 0xDEAD_BEEF,
        handler: Va(TABLE_VA),
    };
    let decoded = codec
        .decode_direction(&pe, state, BytecodeDirection::Ascending)
        .expect("keyless table dispatch decodes");
    assert_eq!(decoded.state_after.handler, Va(TABLE_VA + delta as u64));
}
