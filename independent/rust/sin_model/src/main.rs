/*

Simple sin model in Rust. Plot via matplotlib using python.

Must include command-line argument for the number of epochs i.e. cargo run --release -- 1000

*/

mod model;

use crate::model::Model;
use ndarray::{Array1, Axis, Ix1};
use pyo3::prelude::*;

fn main() {

    let args: Vec<String> = std::env::args().collect();
    let n_epochs = args.get(1).unwrap().parse::<usize>().unwrap();

    let x_data = Array1::linspace(0., 2. * std::f64::consts::PI, 1000);
    let sin_data = x_data.clone().sin();
    let seed = 42u64;

    let mut sin_model = Model::new(
        x_data.clone(),
        sin_data.clone(),
        n_epochs,
        seed
    );

    for i in 0..n_epochs {
        sin_model.train_epoch();
        if i % 10 == 0 && i != 0 {
            println!("{i} epochs complete.");
        };
    }

    let predictions = sin_model.forward_pass(x_data.clone().insert_axis(Axis(1))).into_dyn().squeeze();

    Python::initialize();

    let current_dir = std::env::current_dir().unwrap();
    let plot_dir = current_dir.join("src");

    Python::attach(|py| {

        let sys = PyModule::import(py, "sys").unwrap();

        sys.getattr("path").unwrap()
        .call_method1("insert", (0, plot_dir.to_str().unwrap()))
        .unwrap();

        let module = PyModule::import(py, "plot").unwrap();


        let result = module
            .getattr("plot_data").unwrap()
            .call1( (x_data.to_vec(), sin_data.to_vec(), predictions.into_dimensionality::<Ix1>().unwrap().to_vec(), n_epochs) ).unwrap();

    });

}
