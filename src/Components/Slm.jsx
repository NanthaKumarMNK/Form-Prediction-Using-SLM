import React, { useEffect, useState } from "react";
import * as tf from "@tensorflow/tfjs";
import { TrainData, labels, CHAR_SET } from "./Test";

function Slm() {
  const [model, setModel] = useState(null);
  const [urlInput, setUrlInput] = useState("");
  const [prediction, setPrediction] = useState("");

  const encodeUrl = (url) => {
    const fullUrl = url.startsWith("http") ? url : "https://" + url;
    const path = new URL(fullUrl).pathname.toLowerCase();

    const base = Array.from(path).map((ch) =>
      CHAR_SET.includes(ch) ? CHAR_SET.indexOf(ch) / CHAR_SET.length : 0
    );

    while (base.length < 100) base.push(0);

    const vect = base.slice(0, 100);

    const extra = [
      /(login|log[_-]?in)/.test(path) ? 1 : 0,
      /(signin|sign[_-]?in)/.test(path) ? 1 : 0,
      /(signup|sign[_-]?up)/.test(path) ? 1 : 0,
      /register/.test(path) ? 1 : 0,
    ];

    return [...vect, ...extra];
  };

  useEffect(() => {
    const trainModel = async () => {
      // Prepare tensors
      const xs = tf.tensor2d(TrainData.map((item) => encodeUrl(item.url)));
      const ys = tf.tensor2d(
        TrainData.map((item) => {
          const labelIndex = labels.indexOf(item.label);
          return labels.map((_, i) => (i === labelIndex ? 1 : 0));
        })
      );

      // Defining small model
      const newModel = tf.sequential();
      newModel.add(
        tf.layers.dense({ inputShape: [104], units: 32, activation: "relu" })
      );
      newModel.add(tf.layers.dense({ units: 16, activation: "relu" }));
      newModel.add(
        tf.layers.dense({ units: labels.length, activation: "softmax" })
      );

      newModel.compile({
        optimizer: "adam",
        loss: "categoricalCrossentropy",
        metrics: ["accuracy"],
      });

      // Train
      await newModel.fit(xs, ys, { epochs: 200, batchSize: 8 });
      setModel(newModel);
      console.log("Model training complete!");
    };

    trainModel();
  }, []);
  //Prediction
  const predictUrl = () => {
    if (!model) {
      alert("Model not trained yet!");
      return;
    }
    const input = tf.tensor2d([encodeUrl(urlInput)]);
    const output = model.predict(input);
    const predictionIndex = output.argMax(-1).dataSync()[0];
    setPrediction(labels[predictionIndex]);
  };

  return (
    <div style={{ padding: "50px", fontFamily: "Arial" }}>
      <h1>SLM URL Classifier</h1>
      <p>Model predicts whether a URL is Login, Register, or Other.</p>

      <input
        type="text"
        placeholder="Enter URL to predict"
        value={urlInput}
        onChange={(e) => setUrlInput(e.target.value)}
        style={{ width: "400px", marginRight: "10px" }}
      />
      <button onClick={predictUrl}>Predict</button>

      {prediction && (
        <p>
          Prediction: <strong>{prediction}</strong>
        </p>
      )}
    </div>
  );
}

export default Slm;
