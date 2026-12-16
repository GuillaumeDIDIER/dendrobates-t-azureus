#![feature(generic_const_exprs)]
#![deny(unsafe_op_in_unsafe_fn)]

use calibration_analysis::run_tsc_from_file;
use calibration_results::numa_results::BUCKET_SIZE;
use std::env::args;

const BUCKET_NUMBER: usize = 1500;
fn main() {
    let mut args = args();
    args.next();
    for argument in args {
        let r = run_tsc_from_file::<BUCKET_SIZE, BUCKET_NUMBER>(&argument);
        println!("{argument}: {:?}", r);
    }
}
