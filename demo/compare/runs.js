// Written by experiments/settings.py
const RUNS = {
 "images": [
  "lenna",
  "sunflowers",
  "city"
 ],
 "settings": [
  {
   "name": "Before and after",
   "about": "The trainer's old defaults against the new ones.",
   "versions": [
    {
     "label": "old defaults",
     "flags": "--omega 1 --no-skip",
     "runs": {
      "lenna": {
       "file": "lenna-omega-1-no-skip.webp",
       "psnr": 26.36,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-omega-1-no-skip.webp",
       "psnr": 19.13,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-omega-1-no-skip.webp",
       "psnr": 16.91,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "new defaults",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Omega",
   "about": "How fast the hidden sine waves wiggle.",
   "versions": [
    {
     "label": "1",
     "flags": "--omega 1",
     "runs": {
      "lenna": {
       "file": "lenna-omega-1.webp",
       "psnr": 26.57,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-omega-1.webp",
       "psnr": 19.47,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-omega-1.webp",
       "psnr": 17.03,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "10",
     "flags": "--omega 10",
     "runs": {
      "lenna": {
       "file": "lenna-omega-10.webp",
       "psnr": 28.17,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-omega-10.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-omega-10.webp",
       "psnr": 17.46,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "30",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "60",
     "flags": "--omega 60",
     "runs": {
      "lenna": {
       "file": "lenna-omega-60.webp",
       "psnr": 28.54,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-omega-60.webp",
       "psnr": 19.77,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-omega-60.webp",
       "psnr": 17.15,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Skip connections",
   "about": "Each layer adds to the one before instead of replacing it.",
   "versions": [
    {
     "label": "off",
     "flags": "--no-skip",
     "runs": {
      "lenna": {
       "file": "lenna-no-skip.webp",
       "psnr": 27.97,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-no-skip.webp",
       "psnr": 20.06,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-no-skip.webp",
       "psnr": 17.28,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "on",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Learning rate",
   "about": "How big each training step is.",
   "versions": [
    {
     "label": "0.0003",
     "flags": "--learning_rate 0.0003",
     "runs": {
      "lenna": {
       "file": "lenna-learningrate-0.0003.webp",
       "psnr": 27.45,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-learningrate-0.0003.webp",
       "psnr": 19.72,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-learningrate-0.0003.webp",
       "psnr": 17.06,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "0.001",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "0.003",
     "flags": "--learning_rate 0.003",
     "runs": {
      "lenna": {
       "file": "lenna-learningrate-0.003.webp",
       "psnr": 28.29,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-learningrate-0.003.webp",
       "psnr": 19.93,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-learningrate-0.003.webp",
       "psnr": 17.24,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "0.01",
     "flags": "--learning_rate 0.01",
     "runs": {
      "lenna": {
       "file": "lenna-learningrate-0.01.webp",
       "psnr": 19.48,
       "weights": 1411,
       "failed": true
      },
      "sunflowers": {
       "file": "sunflowers-learningrate-0.01.webp",
       "psnr": 12.05,
       "weights": 1411,
       "failed": true
      },
      "city": {
       "file": "city-learningrate-0.01.webp",
       "psnr": 12.84,
       "weights": 1411,
       "failed": true
      }
     }
    }
   ]
  },
  {
   "name": "Width",
   "about": "Numbers passed between layers. The biggest lever, and the biggest shader.",
   "versions": [
    {
     "label": "8",
     "flags": "--model_size 8",
     "runs": {
      "lenna": {
       "file": "lenna-modelsize-8.webp",
       "psnr": 25.01,
       "weights": 451,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-modelsize-8.webp",
       "psnr": 18.43,
       "weights": 451,
       "failed": false
      },
      "city": {
       "file": "city-modelsize-8.webp",
       "psnr": 15.74,
       "weights": 451,
       "failed": false
      }
     }
    },
    {
     "label": "16",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "32",
     "flags": "--model_size 32",
     "runs": {
      "lenna": {
       "file": "lenna-modelsize-32.webp",
       "psnr": 30.67,
       "weights": 4867,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-modelsize-32.webp",
       "psnr": 21.97,
       "weights": 4867,
       "failed": false
      },
      "city": {
       "file": "city-modelsize-32.webp",
       "psnr": 19.29,
       "weights": 4867,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Layers",
   "about": "Hidden layers, one after another.",
   "versions": [
    {
     "label": "2",
     "flags": "--model_count 2",
     "runs": {
      "lenna": {
       "file": "lenna-modelcount-2.webp",
       "psnr": 26.47,
       "weights": 867,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-modelcount-2.webp",
       "psnr": 19.27,
       "weights": 867,
       "failed": false
      },
      "city": {
       "file": "city-modelcount-2.webp",
       "psnr": 16.68,
       "weights": 867,
       "failed": false
      }
     }
    },
    {
     "label": "4",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "6",
     "flags": "--model_count 6",
     "runs": {
      "lenna": {
       "file": "lenna-modelcount-6.webp",
       "psnr": 28.74,
       "weights": 1955,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-modelcount-6.webp",
       "psnr": 20.6,
       "weights": 1955,
       "failed": false
      },
      "city": {
       "file": "city-modelcount-6.webp",
       "psnr": 17.59,
       "weights": 1955,
       "failed": false
      }
     }
    },
    {
     "label": "8",
     "flags": "--model_count 8",
     "runs": {
      "lenna": {
       "file": "lenna-modelcount-8.webp",
       "psnr": 29.71,
       "weights": 2499,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-modelcount-8.webp",
       "psnr": 20.91,
       "weights": 2499,
       "failed": false
      },
      "city": {
       "file": "city-modelcount-8.webp",
       "psnr": 17.89,
       "weights": 2499,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Training time",
   "about": "Steps of training.",
   "versions": [
    {
     "label": "5,000",
     "flags": "--training 1",
     "runs": {
      "lenna": {
       "file": "lenna-training-1.webp",
       "psnr": 27.69,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-training-1.webp",
       "psnr": 19.83,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-training-1.webp",
       "psnr": 16.89,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "15,000",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "45,000",
     "flags": "--training 9",
     "runs": {
      "lenna": {
       "file": "lenna-training-9.webp",
       "psnr": 28.24,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-training-9.webp",
       "psnr": 19.8,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-training-9.webp",
       "psnr": 17.2,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Position bands",
   "about": "How many wave sizes describe each position before the first layer.",
   "versions": [
    {
     "label": "1",
     "flags": "--coding 1",
     "runs": {
      "lenna": {
       "file": "lenna-coding-1.webp",
       "psnr": 27.11,
       "weights": 1283,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-coding-1.webp",
       "psnr": 19.5,
       "weights": 1283,
       "failed": false
      },
      "city": {
       "file": "city-coding-1.webp",
       "psnr": 17.23,
       "weights": 1283,
       "failed": false
      }
     }
    },
    {
     "label": "2",
     "flags": "--coding 2",
     "runs": {
      "lenna": {
       "file": "lenna-coding-2.webp",
       "psnr": 27.57,
       "weights": 1347,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-coding-2.webp",
       "psnr": 19.91,
       "weights": 1347,
       "failed": false
      },
      "city": {
       "file": "city-coding-2.webp",
       "psnr": 17.04,
       "weights": 1347,
       "failed": false
      }
     }
    },
    {
     "label": "3",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "5",
     "flags": "--coding 5",
     "runs": {
      "lenna": {
       "file": "lenna-coding-5.webp",
       "psnr": 28.1,
       "weights": 1539,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-coding-5.webp",
       "psnr": 20.18,
       "weights": 1539,
       "failed": false
      },
      "city": {
       "file": "city-coding-5.webp",
       "psnr": 17.65,
       "weights": 1539,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Position mapping",
   "about": "The extra position hint: direction from the centre, waves, or the original version.",
   "versions": [
    {
     "label": "polar",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "fourier",
     "flags": "--mapping fourier",
     "runs": {
      "lenna": {
       "file": "lenna-mapping-fourier.webp",
       "psnr": 28.08,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-mapping-fourier.webp",
       "psnr": 19.84,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-mapping-fourier.webp",
       "psnr": 16.99,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "legacy",
     "flags": "--mapping legacy",
     "runs": {
      "lenna": {
       "file": "lenna-mapping-legacy.webp",
       "psnr": 27.69,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-mapping-legacy.webp",
       "psnr": 20.01,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-mapping-legacy.webp",
       "psnr": 17.23,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Colour space",
   "about": "How colours are split up while training.",
   "versions": [
    {
     "label": "ycbcr",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "yuv",
     "flags": "--colorspace yuv",
     "runs": {
      "lenna": {
       "file": "lenna-colorspace-yuv.webp",
       "psnr": 27.95,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-colorspace-yuv.webp",
       "psnr": 20.12,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-colorspace-yuv.webp",
       "psnr": 17.2,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "rgb",
     "flags": "--colorspace rgb",
     "runs": {
      "lenna": {
       "file": "lenna-colorspace-rgb.webp",
       "psnr": 27.97,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-colorspace-rgb.webp",
       "psnr": 19.99,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-colorspace-rgb.webp",
       "psnr": 16.99,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Loss",
   "about": "How the trainer scores mistakes.",
   "versions": [
    {
     "label": "l1",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "mse",
     "flags": "--loss_fn mse",
     "runs": {
      "lenna": {
       "file": "lenna-lossfn-mse.webp",
       "psnr": 29.44,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-lossfn-mse.webp",
       "psnr": 20.35,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-lossfn-mse.webp",
       "psnr": 17.51,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "huber",
     "flags": "--loss_fn huber",
     "runs": {
      "lenna": {
       "file": "lenna-lossfn-huber.webp",
       "psnr": 28.53,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-lossfn-huber.webp",
       "psnr": 20.03,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-lossfn-huber.webp",
       "psnr": 17.28,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  },
  {
   "name": "Activation",
   "about": "The curve each layer bends its numbers with.",
   "versions": [
    {
     "label": "sine",
     "flags": "",
     "runs": {
      "lenna": {
       "file": "lenna-default.webp",
       "psnr": 27.55,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-default.webp",
       "psnr": 19.89,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-default.webp",
       "psnr": 17.18,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "relu",
     "flags": "--activation relu",
     "runs": {
      "lenna": {
       "file": "lenna-activation-relu.webp",
       "psnr": 25.95,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-activation-relu.webp",
       "psnr": 18.78,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-activation-relu.webp",
       "psnr": 16.38,
       "weights": 1411,
       "failed": false
      }
     }
    },
    {
     "label": "tanh",
     "flags": "--activation tanh",
     "runs": {
      "lenna": {
       "file": "lenna-activation-tanh.webp",
       "psnr": 26.14,
       "weights": 1411,
       "failed": false
      },
      "sunflowers": {
       "file": "sunflowers-activation-tanh.webp",
       "psnr": 19.14,
       "weights": 1411,
       "failed": false
      },
      "city": {
       "file": "city-activation-tanh.webp",
       "psnr": 16.57,
       "weights": 1411,
       "failed": false
      }
     }
    }
   ]
  }
 ]
};
