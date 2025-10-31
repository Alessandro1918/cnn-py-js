const fs = require("fs")
const tf = require("@tensorflow/tfjs")
const tfnode = require("@tensorflow/tfjs-node")

const labels = fs.readFileSync("./src/model/labels.txt", "utf8").split("\n")

async function eval() {
  // Load model
  const handler = tfnode.io.fileSystem("./src/model/js/model.json")
  const model = await tf.loadLayersModel(handler)

  // Load file
  const file = process.argv[2]
  const imageBuffer = fs.readFileSync(file)
  const imageUint8Array = new Uint8Array(imageBuffer)
  const decoded = tfnode.node.decodeImage(imageUint8Array, 3)  // 3 channels
  const resized = tf.image.resizeBilinear(decoded, [100, 100]) // Resize to 100x100 (match model input)
  const normalized = resized.div(255)                          // Normalize if needed (check your model’s expected range — assuming [-1, 1])
  const input = normalized.expandDims(0)                       // Add batch dimension: [1, 100, 100, 3]
  
  // Predict
  const prediction = model.predict(input)                      // Tensor { kept: false, isDisposedInternal: false, shape: [ 1, 151 ], dtype: 'float32', size: 151, strides: [ 151 ], dataId: {}, id: 1440, rankType: '2', scopeId: 8 }
  const predictionData = await prediction.data()               // [9.663401634441016e-9, 4.212341995990551e-18, 3.6908961130455165e-12, ...]
  const predictionIndex = predictionData.indexOf(Math.max(...predictionData))    // 103
  const predictionClass = labels[predictionIndex]                                // Pikachu
  const predictionProbability = 100 * predictionData[predictionIndex].toFixed(4) // 51.42
  console.log(`${file}: ${predictionClass} (${predictionProbability}%)`)
}

eval()
