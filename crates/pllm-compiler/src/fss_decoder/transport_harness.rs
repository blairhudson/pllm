// Intermediate observations exist only when the compiler's test build also
// instruments its Driver and kernel walk.
macro_rules! transport_test_observer {
    (endpoint) => {
        fn observe(&mut self, _selection: usize, _node: usize, _shape: &[usize], _shares: &[u64]) {}
    };
    (driver) => {
        fn observe(&mut self, selection: usize, node: usize, shape: &[usize], shares: &[u64]) {
            self.transport.observe(selection, node, shape, shares);
        }
    };
}

include!("../../../pllm-runtime/src/fss_decoder/transport.rs");

pub(super) fn quote_fixed_windows() -> (BatchResources, ReceiveResources) {
    (BatchResources::new().unwrap(), ReceiveResources::new().unwrap())
}

#[path = "transport_tests.rs"]
pub(super) mod tests;
