use rand::{Rng, rng};



const TRAIN: [[f64; 3]; 4] = [
    [0.0, 0.0, 1.0],
    [0.0, 1.0, 1.0],
    [1.0, 0.0, 1.0],
    [1.0, 1.0, 0.0]
];


fn sigmoid(x: f64) -> f64{
    1.0/(1.0+(-x).exp())
}

fn cost(w1: f64, w2: f64, b: f64) -> f64{
    let mut res = 0.0;

    for i in TRAIN{
        let x1 = i[0];
        let x2 = i[1];
        let y = sigmoid(x1*w1 + x2*w2 + b);
        let d = y - i[2];
        res += d*d;
    }
    res /= TRAIN.len() as f64;
    res
}


pub fn start(){
    
    let mut rnd = rng();

    let mut w1 = rnd.random::<f64>();
    let mut w2 = rnd.random::<f64>();
    let mut b = rnd.random::<f64>();

    let eps = 1e-1;
    let rate = 1e-1;

    for _ in 0..500000{
        let c = cost(w1, w2, b);
        let dw1 = (cost(w1+eps, w2, b)-c)/eps;
        let dw2 = (cost(w1, w2+eps, b)-c)/eps;
        let db = (cost(w1, w2, b+eps)-c)/eps;

        w1 -= rate*dw1;
        w2 -= rate*dw2;
        b -= rate*db;

        //rint_result(c, w1, w2, b);
    }

    print_result(cost(w1, w2, b), w1, w2, b);

    for i in 0..2 {
        for j in 0..2 {
            let p = predict(i, j, w1, w2, b).round();
            println!("{i} | {j}  =  {p}");
        }
    }

}


fn print_result(c: f64, w1: f64, w2: f64, b: f64){
    println!("Cost: {c}, W1: {w1}, W2: {w2}, B: {b}")
}

fn predict(x1: i32, x2: i32, w1: f64, w2: f64, b: f64) -> f64{
    sigmoid((x1 as f64)*w1 + (x2 as f64)*w2 + b)
}