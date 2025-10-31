# CNN .py -> .js converter

Convert a ML model from Tensorflow (Python) to JSON (Javascript).
https://www.tensorflow.org/js/tutorials/conversion/import_keras

## 🗂️ Usage:

Step 1: Convert input .h5 (py) file model  to .json (js):

  - Start a [Python Virtual Environment](https://docs.python.org/3/library/venv.html):
```bash
  $ pip3 install virtualenv     # download virtualenv package
  $ python3 -m venv .venv       # create ".venv" folder at current dir
  $ . .venv/bin/activate        # start the environment
  $ pip install --upgrade pip   # update pip
```

  - Install the required libs:
```bash
  $ pip install tensorflowjs    # download dependencies
```

  - Run
```bash
  $ tensorflowjs_converter --input_format keras \
                           path/to/my_model.h5 \
                           path/to/tfjs_target_dir
  Ex:
  $ tensorflowjs_converter --input_format keras src/model/py/model.h5 src/model/js
```

  - Exit python env:
```bash
  $ deactivate
```

Step 2: Use the outpu model:

  - Start new Node env;

  - Install the required libs:
```bash
  $ npm install   # download dependencies
```

  - Use the  model to classify some images from the Test set:
```bash
  $ node src/index.js assets/test_pikachu.jpg
```
