fn main() {
    println!("cargo:rerun-if-changed=src/signpost.c");
    println!("cargo:rerun-if-changed=src/input_pages.c");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new()
            .file("src/signpost.c")
            .file("src/input_pages.c")
            .compile("j2k_metal_signpost");
    }
}
