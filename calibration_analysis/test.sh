#!/bin/sh

set -ex

OUTPUT=`cargo clean && cargo build --release --bin migrate_results 2>&1`
! echo "$OUTPUT" | grep -c "error: the compiler unexpectedly panicked. this is a bug."
#test $COUNT -eq 0

