"use client";

import * as tf from '@tensorflow/tfjs';
import { useState, useEffect } from 'react';

interface WasteClassification {
  category: (typeof LABELS)[number];
  confidence: number;
  details: {
    recyclable: boolean;
    disposalMethod: string;
    environmentalImpact: string;
  };
}

// The model's output order: the alphabetical order of the training folders.
// Keep it the same as LABELS in training/train_model.py.
const LABELS = ['compost', 'containers', 'paper', 'waste'] as const;

const MODEL_URL = '/models/waste_classifier/model.json';
const INPUT_SIZE = 224;
// Phone photos are first shrunk to about the size of the training photos.
const MAX_PHOTO_SIDE = 512;

const CATEGORY_DETAILS = {
  paper: {
    recyclable: true,
    disposalMethod: 'Paper recycling bin',
    environmentalImpact: 'Saves trees and reduces landfill waste',
    items: ['coffee cups (no lids)', 'office paper', 'newspaper', 'magazines', 'cardboard']
  },
  containers: {
    recyclable: true,
    disposalMethod: 'Container recycling bin',
    environmentalImpact: 'Reduces plastic waste and saves energy',
    items: ['plastic bottles', 'glass bottles', 'aluminum cans', 'milk cartons']
  },
  compost: {
    recyclable: true,
    disposalMethod: 'Compost bin',
    environmentalImpact: 'Creates nutrient-rich soil and reduces methane emissions',
    items: ['food waste', 'paper towels', 'compostable containers']
  },
  waste: {
    recyclable: false,
    disposalMethod: 'Waste bin',
    environmentalImpact: 'Cannot be recycled - goes to landfill',
    items: ['coffee cup lids', 'straws', 'chip bags']
  }
} as const;

let modelPromise: Promise<tf.GraphModel> | null = null;

const loadModel = () => {
  modelPromise ??= (async () => {
    await tf.ready();
    const model = await tf.loadGraphModel(MODEL_URL);
    // The first prediction is slow, so do it before the user is waiting for one.
    const warmup = tf.tidy(() => model.predict(tf.zeros([1, INPUT_SIZE, INPUT_SIZE, 3])) as tf.Tensor);
    await warmup.data();
    warmup.dispose();
    return model;
  })().catch((err) => {
    modelPromise = null; // let the next attempt try again
    throw err;
  });
  return modelPromise;
};

export const useWasteClassifier = () => {
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadModel()
      .catch((err) => {
        console.error('Error loading model:', err);
        setError('The waste scanner could not load. Check your connection, then try a photo again.');
      })
      .finally(() => setIsLoading(false));
  }, []);

  const classifyImage = async (imageData: ImageData): Promise<WasteClassification> => {
    const model = await loadModel(); // waits if the model is still downloading
    setError(null);

    const output = tf.tidy(() => {
      const pixels = tf.browser.fromPixels(imageData);
      // Pixel values stay 0 to 255, because the model does its own scaling.
      const resized = tf.image.resizeBilinear(pixels, [INPUT_SIZE, INPUT_SIZE], false, true);
      return model.predict(resized.expandDims(0)) as tf.Tensor;
    });
    const probabilities = Array.from(await output.data());
    output.dispose();

    const best = probabilities.indexOf(Math.max(...probabilities));
    const category = LABELS[best];
    return {
      category,
      confidence: Math.round(probabilities[best] * 100),
      details: CATEGORY_DETAILS[category]
    };
  };

  return { classifyImage, isLoading, error };
};

export const getImageDataFromFile = async (file: File): Promise<ImageData> => {
  return new Promise((resolve, reject) => {
    if (!file.type.startsWith('image/')) {
      reject(new Error('Invalid file type. Please provide an image file.'));
      return;
    }

    const img = new Image();
    const url = URL.createObjectURL(file);

    img.onload = () => {
      URL.revokeObjectURL(url);
      
      const canvas = document.createElement('canvas');
      const scale = Math.min(1, MAX_PHOTO_SIDE / Math.max(img.width, img.height));
      canvas.width = Math.max(1, Math.round(img.width * scale));
      canvas.height = Math.max(1, Math.round(img.height * scale));
      const ctx = canvas.getContext('2d');
      
      if (!ctx) {
        reject(new Error('Failed to get canvas context'));
        return;
      }

      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      try {
        resolve(ctx.getImageData(0, 0, canvas.width, canvas.height));
      } catch (err) {
        reject(new Error('Failed to extract image data: ' + (err instanceof Error ? err.message : 'Unknown error')));
      }
    };

    img.onerror = () => {
      URL.revokeObjectURL(url);
      reject(new Error('Failed to load image'));
    };

    img.src = url;
  });
};