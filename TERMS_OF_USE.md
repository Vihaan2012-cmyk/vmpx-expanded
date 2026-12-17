# Terms of Use

**Last updated: 2026-12-17**

These Terms of Use ("Terms") govern your access to and use of **vmpx-expanded** and
all of its components, tools, libraries, binaries, source code, documentation, and
associated materials (collectively, the "Project" or the "Software"). The Project
is a research toolkit for the static and dynamic analysis of software-protection
systems — including unpacking, devirtualization, disassembly, emulation, symbolic
execution, binary instrumentation, and the reconstruction of protected
executables.

By downloading, cloning, building, installing, running, linking against, or
otherwise using any part of the Project, you ("you", "the User") acknowledge that
you have read, understood, and agree to be bound by these Terms. **If you do not
agree, do not use the Project.**

These Terms supplement, and do not replace, the Project's software license (see
[LICENSE](LICENSE)). In the event of a conflict between these Terms and that
license with respect to the *grant of copyright permissions*, the license
controls; these Terms govern the *conditions and expectations of use*.

---

## 1. Summary (non-binding)

This section is a plain-language summary for convenience only. The binding terms
are the numbered sections that follow.

- The Project is for **legitimate security research, education, interoperability,
  and the analysis of software you own or are authorized to analyze.**
- **You are solely responsible** for ensuring your use is lawful in your
  jurisdiction and permitted by any agreement that applies to the binaries you
  analyze.
- Do **not** use the Project to infringe copyrights, to pirate or redistribute
  protected software, to attack systems you do not own or lack permission to test,
  or to build or deploy malware.
- The Project is provided **"as is", with no warranty**, and the authors accept
  **no liability** for how you use it.

---

## 2. Definitions

- **"Target"** — any binary, file, image, process, or system that you analyze,
  transform, instrument, emulate, or reconstruct using the Project.
- **"Protection System"** — any packer, virtualizer, obfuscator, licensing,
  anti-tamper, or anti-analysis mechanism applied to a Target (for example,
  VMProtect or Themida/WinLicense).
- **"Authorized"** — you own the Target, or you hold explicit, current, written
  permission from the rights holder or system owner sufficient to perform the acts
  in question, or your acts fall squarely within a statutory exemption that applies
  to you (see Section 7).
- **"Output"** — any artifact the Project produces from a Target, including
  unpacked images, recovered source or pseudocode, rebuilt or grafted executables,
  traces, snapshots, and reports.

## 3. Purpose and Intended Use

The Project exists to advance the state of the art in software-protection
research and defensive security. Its intended and permitted uses include, without
limitation:

- Security research, vulnerability research, and the academic study of
  software-protection techniques.
- Malware analysis and the controlled, sandboxed examination of hostile samples.
- Interoperability research and the recovery of information necessary to make
  independently created software work with existing software.
- Analysis, auditing, hardening, debugging, and recovery of software **that you
  own or are authorized to analyze**.
- Education and training in reverse engineering, program analysis, and compiler
  and virtual-machine internals.
- Capture-the-Flag (CTF) competitions and other authorized exercises.

Technical capability is not a grant of permission. The existence of a feature in
the Project does not mean you are authorized to apply it to any particular Target.

## 4. Permitted Use

You may use the Project only when **all** of the following are true:

1. Your use is for a purpose described in Section 3;
2. You are **Authorized** with respect to every Target you process; and
3. Your use complies with all applicable laws, regulations, contracts, and
   third-party rights (see Sections 6 and 7).

You are responsible for determining, **before** you process a Target, whether
these conditions are met. When in doubt, obtain written authorization or do not
proceed.

## 5. Prohibited Use

You must **not** use the Project to do, attempt, enable, or assist any of the
following:

1. **Infringe intellectual-property rights** — including copying, modifying,
   distributing, or creating derivative works of software, assets, or other
   protected material without the right to do so.
2. **Pirate or defeat licensing** — removing, disabling, forging, or circumventing
   a Protection System, license check, activation, digital-rights-management, or
   copy-protection mechanism on software you do not own and are not Authorized to
   modify, including to enable use you have not paid for or been granted.
3. **Redistribute cracked, unpacked, or de-protected software** or any Output that
   embeds third-party code you lack the right to distribute.
4. **Attack systems you do not own or lack permission to test** — including
   unauthorized access, disruption, or exfiltration, and any use that would
   violate computer-misuse or unauthorized-access laws.
5. **Develop, weaponize, obfuscate, or deploy malware**, ransomware, or other code
   intended to cause harm, or to facilitate such deployment against third parties.
6. **Evade security controls for a malicious purpose**, conduct denial-of-service
   attacks, perform mass or indiscriminate targeting, or compromise supply chains.
7. **Violate the terms of any agreement** (such as an end-user license agreement,
   terms of service, or non-disclosure agreement) that governs a Target.
8. **Violate any applicable law or regulation**, including export-control and
   sanctions laws (see Section 7).
9. **Misrepresent Output as genuine, endorsed, or original** when it is not, or use
   Output to deceive.

This list is illustrative, not exhaustive.

## 6. Authorization and Ownership

You represent and warrant, for every Target you process, that you are Authorized.
The burden of establishing authorization is entirely yours. The authors of the
Project cannot and do not verify your authorization, ownership, or purpose, and
assume you are acting lawfully and within these Terms.

If you are performing work for a client or employer (for example, a penetration
test or an incident response engagement), you are responsible for ensuring that
the scope of your engagement covers your use of the Project, and that any required
authorizations are in place and current.

## 7. Legal Compliance

Reverse engineering, circumvention, and related activities are regulated
differently across jurisdictions, and the law in this area is nuanced.

- In the United States, 17 U.S.C. § 1201 prohibits circumventing certain
  technological protection measures but contains statutory exemptions and
  administrative exemptions (for example, for good-faith security research,
  interoperability, and encryption research) that are subject to conditions and
  change over time.
- In the European Union, Directive 2009/24/EC permits certain acts of reproduction
  and decompilation for interoperability and error correction, subject to
  conditions.
- Other jurisdictions have their own, sometimes stricter or more permissive, rules,
  including computer-misuse statutes, contract law, and trade-secret law.

**You are responsible for knowing and complying with the laws that apply to you.**
Nothing in the Project or these Terms is an assurance that any particular use is
lawful in your situation. You are also responsible for compliance with all
applicable **export-control and sanctions** laws and must not export, re-export, or
provide the Project or Output to any embargoed destination or prohibited party.

## 8. Third-Party Materials, Trademarks, and No Affiliation

The Project may interoperate with, reference, or analyze third-party software and
Protection Systems. All third-party names, product names, trademarks, and
registered trademarks — including, without limitation, **VMProtect**, **Themida**,
and **WinLicense** — are the property of their respective owners and are used for
identification and descriptive purposes only.

The Project is an **independent** research effort. It is **not affiliated with,
sponsored by, endorsed by, or connected to** any vendor whose products it is
capable of analyzing. No such vendor has reviewed, approved, or supports the
Project.

The Project does not grant you any rights in third-party software, and does not
include and is not a substitute for any license you may need from a third party.

## 9. Dual-Use Acknowledgment

You acknowledge that reverse-engineering and program-analysis tools are inherently
dual-use: the same technique that defends, audits, or recovers software can be
misused to attack or infringe. You accept full responsibility for operating on the
lawful, authorized, defensive side of that line. The Project's authors provide the
tools for legitimate purposes and **expressly disclaim any intent to facilitate
unlawful conduct.**

## 10. Output Is Your Responsibility

You are solely responsible for every Output you generate and for what you do with
it, including whether you may lawfully create, retain, modify, run, or distribute
it. Output derived from a Target may remain subject to the intellectual-property
rights, license terms, and legal protections that applied to that Target.

## 11. Samples and Sandboxing

When analyzing potentially hostile Targets, you are responsible for appropriate
containment and for protecting your own systems, networks, and data, and those of
others. Where the Project offers sandboxed or observation-only modes, you are
responsible for understanding their limits; where you choose modes that execute
untrusted code, you do so at your own risk and must ensure adequate isolation.

## 12. No Warranty

THE PROJECT AND ALL OUTPUT ARE PROVIDED **"AS IS" AND "AS AVAILABLE", WITHOUT
WARRANTY OF ANY KIND**, EXPRESS, IMPLIED, OR STATUTORY, INCLUDING WITHOUT
LIMITATION ANY WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE,
TITLE, NON-INFRINGEMENT, ACCURACY, OR THAT THE PROJECT WILL BE UNINTERRUPTED,
ERROR-FREE, OR SECURE. The authors do not warrant that Output is correct,
complete, faithful to a Target, or safe to run.

## 13. Limitation of Liability

TO THE MAXIMUM EXTENT PERMITTED BY LAW, IN NO EVENT WILL THE PROJECT'S AUTHORS,
CONTRIBUTORS, OR COPYRIGHT HOLDERS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, WITHOUT LIMITATION, LOSS
OF DATA, PROFITS, GOODWILL, OR BUSINESS INTERRUPTION, OR LEGAL LIABILITY YOU INCUR
TO THIRD PARTIES) ARISING OUT OF OR IN CONNECTION WITH THE PROJECT OR ITS USE,
WHETHER IN CONTRACT, TORT, OR OTHERWISE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH
DAMAGES. Your sole and exclusive remedy for dissatisfaction with the Project is to
stop using it.

## 14. Indemnification

You agree to indemnify, defend, and hold harmless the Project's authors,
contributors, and copyright holders from and against any claims, liabilities,
damages, losses, and expenses (including reasonable legal fees) arising out of or
in any way connected with your use of the Project or any Output, your violation of
these Terms, or your violation of any law or third-party right.

## 15. No Legal Advice

Nothing in the Project, its documentation, or these Terms constitutes legal advice.
If you are unsure whether a particular use is lawful or authorized, consult
qualified legal counsel in your jurisdiction **before** proceeding.

## 16. Responsible Disclosure

If your research reveals a security vulnerability in third-party software, you are
encouraged to follow coordinated, responsible-disclosure practices and to respect
any applicable disclosure policies. Do not use the Project to exploit a
vulnerability against systems or users without authorization.

## 17. Changes to These Terms

These Terms may be updated from time to time. Material changes will be reflected by
updating the "Last updated" date above. Your continued use of the Project after a
change constitutes acceptance of the revised Terms. If you do not agree to a
change, stop using the Project.

## 18. Severability and No Waiver

If any provision of these Terms is held unenforceable, that provision will be
limited or severed to the minimum extent necessary, and the remaining provisions
will remain in full force and effect. The authors' failure to enforce any
provision is not a waiver of the right to do so later.

## 19. Entire Understanding

These Terms, together with the [LICENSE](LICENSE), constitute the entire
understanding between you and the Project's authors regarding your use of the
Project, and supersede any prior understandings on that subject.

---

*By using vmpx-expanded you affirm that your use is lawful, authorized, and within
the scope described above. If it is not, you are not permitted to use the Project.*
