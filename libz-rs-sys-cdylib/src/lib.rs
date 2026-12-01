extern crate libz_rs_sys;

pub use libz_rs_sys::*;

#[cfg(not(any(panic = "abort", feature = "__internal-test", test, doc, miri)))]
compile_error!("the distributed C library requires panic=\"abort\"");
