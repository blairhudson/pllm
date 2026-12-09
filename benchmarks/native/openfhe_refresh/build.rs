use std::{env, path::Path};

fn link_static(directory: &str, libraries: &[&str]) {
    println!("cargo:rerun-if-env-changed={directory}");
    let directory = env::var(directory).expect("set the library directory per README.md");
    let directory = Path::new(&directory);
    println!("cargo:rustc-link-search=native={}", directory.display());
    for library in libraries {
        let archive = directory.join(format!("lib{library}.a"));
        println!("cargo:rerun-if-changed={}", archive.display());
        println!("cargo:rustc-link-lib=static={library}");
    }
}

fn main() {
    link_static("PLLM_OPENFHE_PROBE_LIBDIR", &["pllm_openfhe_probe"]);
    link_static(
        "PLLM_OPENFHE_LIBDIR",
        &[
            "OPENFHEpke_static",
            "OPENFHEbinfhe_static",
            "OPENFHEcore_static",
        ],
    );
    match env::var("CARGO_CFG_TARGET_OS").as_deref() {
        Ok("macos") => println!("cargo:rustc-link-lib=dylib=c++"),
        Ok("linux") => println!("cargo:rustc-link-lib=dylib=stdc++"),
        _ => panic!("the standalone OpenFHE probe supports macOS and Linux"),
    }
}
