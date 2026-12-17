//! Dump the vmpx-studio program model for a binary as JSON (the data layer the
//! Ghidra-style workbench renders). usage: vmpx-model <image>
fn main() {
    let path = std::env::args().nth(1).expect("usage: vmpx-model <image>");
    let bytes = std::fs::read(&path).expect("read image");
    match vmpx_studio::program_model(&bytes) {
        Ok(model) => println!("{}", serde_json::to_string_pretty(&model).unwrap()),
        Err(e) => {
            eprintln!("program_model failed: {e}");
            std::process::exit(1);
        }
    }
}
