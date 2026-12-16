#![feature(generic_const_exprs)]
#![deny(unsafe_op_in_unsafe_fn)]

use calibration_results::numa_results::BUCKET_SIZE;
use std::env::args;

/* TODO : Evaluate if ndarray would be better than our current hashmaps*/

const BUCKET_NUMBER: usize = 3000;
fn main() {
    if let Ok(num_threads) = std::thread::available_parallelism() {
        let rayon_thread = (num_threads.get() * 15) >> 4;
        println!("Using {} cores", rayon_thread);
        rayon::ThreadPoolBuilder::new()
            .num_threads(rayon_thread)
            .build_global()
            .unwrap();
    }

    let mut args = args();
    args.next();
    for argument in args {
        let r = calibration_analysis::run_analysis_from_file::<BUCKET_SIZE, { BUCKET_NUMBER / 2 }>(
            &argument,
        );
        println!("{argument}: {:?}", r);
    }
}
