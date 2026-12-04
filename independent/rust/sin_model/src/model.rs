use std::collections::HashMap;
use rand::{prelude::*, SeedableRng, rngs::StdRng};
use rand_distr::{Normal};
use ndarray::{Array2, Array1, Axis};

pub struct Model {

    weights: HashMap<String, Array2<f64>>,
    biases: HashMap<String, Array2<f64>>,
    cache: HashMap<String, Array2<f64>>,
    gradients: HashMap<String, Array2<f64>>,
    input_size: usize,
    output_size: usize,
    learning_rate: f64,
    input_data: Array1<f64>,
    target_data: Array1<f64>,
    activation_function: fn(Array2<f64>) -> Array2<f64>,

}

impl Model {

    pub fn new(input_data: Array1<f64>, target_data: Array1<f64>, hidden_size: usize, seed: u64) -> Self {
        // three layer model
    
        let mut rng: StdRng = StdRng::seed_from_u64(seed);
        let normal: Normal<f64> = Normal::new(0., 1.).unwrap();

        let input_size: usize = 1; 
        let output_size: usize = 1;
        let mut model = Self {
            input_size,
            output_size,
            input_data, 
            target_data,
            learning_rate: 0.001f64,
            weights: HashMap::<String, Array2<f64>>::new(),
            biases: HashMap::<String, Array2<f64>>::new(),
            cache: HashMap::<String, Array2<f64>>::new(),
            gradients: HashMap::<String, Array2<f64>>::new(),
            activation_function: |x| x.tanh(),
        };
        model.weights.insert(
        "W1".to_string(),
        Array2::from_shape_fn((input_size, hidden_size), |_| normal.sample(&mut rng)),
        );
        model.biases.insert(
        "B1".to_string(),
        Array2::zeros((1, hidden_size)),
        );
        model.weights.insert(
        "W2".to_string(),
        Array2::from_shape_fn((hidden_size, hidden_size), |_| normal.sample(&mut rng)),
        );
        model.biases.insert(
        "B2".to_string(),
        Array2::zeros((1, hidden_size)),
        );
        model.weights.insert(
        "W3".to_string(),
        Array2::from_shape_fn((hidden_size, output_size), |_| normal.sample(&mut rng)),
        );
        model.biases.insert(
        "B3".to_string(),
        Array2::zeros((1, output_size)),
        );
        
        return model;
    }

    pub fn forward_pass(&mut self, input: Array2<f64>) -> Array2<f64> {

        let z1 = input.dot(self.weights.get("W1").unwrap()) + self.biases.get("B1").unwrap(); 
        let a1 = (self.activation_function)(z1.clone());

        let z2 = a1.dot(self.weights.get("W2").unwrap()) + self.biases.get("B2").unwrap(); 
        let a2 = (self.activation_function)(z2.clone());

        let z3 = a2.dot(self.weights.get("W3").unwrap()) + self.biases.get("B3").unwrap(); 

        self.cache.insert("Z1".to_string(), z1.clone());
        self.cache.insert("Z2".to_string(), z2.clone());
        self.cache.insert("Z3".to_string(), z3.clone());
        self.cache.insert("A1".to_string(), a1.clone());
        self.cache.insert("A2".to_string(), a2.clone());
        self.cache.insert("input".to_string(), input.clone());

        return z3;
    }

    pub fn loss_and_gradient(&mut self) -> (f64, Array1<f64>) {

        let residuals = &self.cache.get("Z3").unwrap().column(0) - &self.target_data;
        let loss = (residuals.powi(2)).mean().unwrap()/2.;

        let grad_predictions = residuals / self.target_data.len() as f64;

        return (loss, grad_predictions)
    }

    pub fn backward_pass(&mut self) {

        let (_, grad_predictions) = self.loss_and_gradient();
        let mut gradients = HashMap::<String, Array2<f64>>::new();

        let d3 = grad_predictions.insert_axis(Axis(1));
        gradients.insert("W3".to_string(), self.cache.get("A2").unwrap().t().dot(&d3));
        gradients.insert("B3".to_string(), Array2::<f64>::ones((1, 1)) * d3.sum_axis(Axis(0)));

        let grad_2 = d3.dot(&self.weights.get("W3").unwrap().t());
        let d2 = grad_2 * (1. - self.cache.get("A2").unwrap().powi(2));
        gradients.insert("W2".to_string(), self.cache.get("A1").unwrap().t().dot(&d2));
        gradients.insert("B2".to_string(), Array2::<f64>::ones((1, 1)) * d2.sum_axis(Axis(0)));

        let grad_1 = d2.dot(&self.weights.get("W2").unwrap().t());
        let d1 = grad_1 * (1. - self.cache.get("A1").unwrap().powi(2));
        gradients.insert("W1".to_string(), self.cache.get("input").unwrap().t().dot(&d1));
        gradients.insert("B1".to_string(), Array2::<f64>::ones((1, 1)) * d1.sum_axis(Axis(0)));

        self.gradients = gradients;
    }

    pub fn rms(&mut self, reference: Array2<f64>) -> f64 {

        let differences = self.cache.get("Z3").unwrap() - reference;
        let mean_squared_differences = differences.powi(2).mean().unwrap();

        return mean_squared_differences.sqrt();
    }

    pub fn update_parameters(&mut self) {

        self.weights.insert(
            "W1".to_string(),
            self.weights.get("W1").unwrap().clone() - self.learning_rate * self.gradients.get("W1").unwrap()
        );

        self.weights.insert(
            "W2".to_string(),
            self.weights.get("W2").unwrap().clone() - self.learning_rate * self.gradients.get("W2").unwrap()
        );

        self.weights.insert(
            "W3".to_string(),
            self.weights.get("W3").unwrap().clone() - self.learning_rate * self.gradients.get("W3").unwrap()
        );

        self.biases.insert(
            "B1".to_string(),
            self.biases.get("B1").unwrap().clone() - self.learning_rate * self.gradients.get("B1").unwrap()
        );

        self.biases.insert(
            "B2".to_string(),
            self.biases.get("B2").unwrap().clone() - self.learning_rate * self.gradients.get("B2").unwrap()
        );

        self.biases.insert(
            "B3".to_string(),
            self.biases.get("B3").unwrap().clone() - self.learning_rate * self.gradients.get("B3").unwrap()
        );

    }

    pub fn train_epoch(&mut self) {

        self.forward_pass(self.input_data.clone().insert_axis(Axis(1)));
        self.loss_and_gradient();
        self.backward_pass();
        self.update_parameters();

    }

}