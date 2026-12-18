mod alchemical;
mod engine;
mod metrics;
pub(crate) mod scan;
mod structure;
mod trajectory;

use pyo3::prelude::*;

pub use engine::PyEngine;
pub use metrics::{PyHydrogenBond, PyMetric, PyMetricsData, PyMetricsOptions, PyPocket};
pub use scan::{
    complete_command, mutate_sequence, scan_radial, scan_stability, scan_stability_ranges,
    validate_sequence, version,
};
pub use structure::{PyEnv, PyStructure};
pub use trajectory::{PyTrajectoryConfig, PyTrajectoryFormat};

#[pymodule]
fn spice_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyStructure>()?;
    m.add_class::<PyEnv>()?;
    m.add_class::<PyEngine>()?;
    m.add_class::<PyMetric>()?;
    m.add_class::<PyMetricsOptions>()?;
    m.add_class::<PyHydrogenBond>()?;
    m.add_class::<PyPocket>()?;
    m.add_class::<PyMetricsData>()?;
    m.add_class::<PyTrajectoryFormat>()?;
    m.add_class::<PyTrajectoryConfig>()?;
    m.add_function(wrap_pyfunction!(mutate_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(validate_sequence, m)?)?;
    m.add_function(wrap_pyfunction!(scan_stability, m)?)?;
    m.add_function(wrap_pyfunction!(scan_stability_ranges, m)?)?;
    m.add_function(wrap_pyfunction!(scan_radial, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(complete_command, m)?)?;
    #[cfg(feature = "dock")]
    crate::dock::py_bindings::register(m)?;
    alchemical::register(m)?;
    Ok(())
}
