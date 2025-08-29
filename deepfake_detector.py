# ==============================
# Setup
# ==============================
!pip install tensorflow tensorflow-model-optimization opencv-python-headless --quiet

import os
import glob
import cv2
import numpy as np
import random
import tensorflow as tf
from sklearn.model_selection import train_test_split
from tensorflow.keras import callbacks
import pickle
import hashlib

# ==============================
# PatentAlignedDeepfakeDetector (simplified core version with cache)
# ==============================
from tensorflow.keras import layers, Input, Model
from tensorflow.keras.applications import InceptionResNetV2, EfficientNetB4
from tensorflow.keras.applications.inception_resnet_v2 import preprocess_input as irv2_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as eff_preprocess

class PatentAlignedDeepfakeDetector:
    def __init__(self, max_frames=8, resize_to=(224,224), ascii_grid=(80,40), ascii_stats_dim=32):
        self.max_frames = max_frames
        self.resize_to = resize_to
        self.ascii_grid = ascii_grid
        self.ascii_stats_dim = ascii_stats_dim
        self.model = None

        self.ASCII_CHARS = "@%#*+=-:. "
        self.intensity_bins = np.linspace(0, 255, len(self.ASCII_CHARS))

        # cache directory
        self.cache_dir = "/content/frame_cache"
        os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_key(self, video_path):
        """hash video path to unique cache file name"""
        return os.path.join(self.cache_dir, hashlib.md5(video_path.encode()).hexdigest() + ".pkl")

    def vectorized_ascii_conversion(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        H, W = gray.shape
        gh, gw = self.ascii_grid
        crop_h = (H // gh) * gh
        crop_w = (W // gw) * gw
        gray = gray[:crop_h, :crop_w]
        cell_h, cell_w = crop_h // gh, crop_w // gw
        cells = gray.reshape(gh, cell_h, gw, cell_w)
        means = cells.mean(axis=(1,3))
        ascii_idx = np.digitize(means, self.intensity_bins) - 1
        ascii_idx = np.clip(ascii_idx, 0, len(self.ASCII_CHARS)-1)
        ascii_vals = np.array([ord(self.ASCII_CHARS[i]) for i in ascii_idx.flatten()]).reshape(ascii_idx.shape)
        ascii_img = np.stack([ascii_vals]*3, axis=-1).astype(np.float32)
        ascii_img = cv2.resize(ascii_img, self.resize_to)
        return ascii_img

    def compute_ascii_stats(self, ascii_frames):
        entropies = []
        for frame in ascii_frames:
            grid = frame[:,:,0].astype(np.uint8)
            flat = grid.flatten().tolist()
            if len(flat) < 3:
                entropies.append((0,0)); continue
            bigrams = [tuple(flat[i:i+2]) for i in range(len(flat)-1)]
            trigrams = [tuple(flat[i:i+3]) for i in range(len(flat)-2)]
            bg_p = np.array(list(dict.fromkeys(bigrams)), dtype=object)
            entropies.append((len(bigrams), len(trigrams)))
        packed = np.mean(entropies, axis=0)
        reps = int(np.ceil(self.ascii_stats_dim/packed.size))
        return np.tile(packed, reps)[:self.ascii_stats_dim].astype(np.float32)

    def extract_frames_dual_path(self, video_path):
        # check cache
        cache_file = self._cache_key(video_path)
        if os.path.exists(cache_file):
            with open(cache_file,"rb") as f:
                return pickle.load(f)

        cap = cv2.VideoCapture(video_path)
        pixel_frames, ascii_frames = [], []
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames > self.max_frames:
            indices = np.linspace(0, total_frames-1, self.max_frames, dtype=int)
        else:
            indices = range(min(total_frames, self.max_frames))
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret: continue
            frame = cv2.resize(frame, self.resize_to)
            frame = frame[:,:,::-1]
            pixel_frames.append(frame)
            ascii_frames.append(self.vectorized_ascii_conversion(frame))
        cap.release()
        while len(pixel_frames) < self.max_frames:
            pixel_frames.append(pixel_frames[-1] if pixel_frames else np.zeros((*self.resize_to,3),np.uint8))
            ascii_frames.append(ascii_frames[-1] if ascii_frames else np.zeros((*self.resize_to,3),np.uint8))

        pixel_frames = np.stack(pixel_frames)[:self.max_frames]
        ascii_frames = np.stack(ascii_frames)[:self.max_frames]
        ascii_stats = self.compute_ascii_stats(ascii_frames)

        data = (pixel_frames, ascii_frames, ascii_stats)
        with open(cache_file,"wb") as f: pickle.dump(data,f)
        return data

    def build_patent_aligned_model(self):
        T,H,W = self.max_frames, *self.resize_to
        pix_in = Input((T,H,W,3), name="pixel_input")
        asc_in = Input((T,H,W,3), name="ascii_input")
        stats_in = Input((self.ascii_stats_dim,), name="ascii_stats_input")

        irv2 = InceptionResNetV2(include_top=False, weights="imagenet", pooling="avg", input_shape=(H,W,3))
        effb4 = EfficientNetB4(include_top=False, weights="imagenet", pooling="avg", input_shape=(H,W,3))
        irv2.trainable = False; effb4.trainable = False

        pix = layers.TimeDistributed(layers.Lambda(lambda x: irv2(irv2_preprocess(x))))(pix_in)
        asc = layers.TimeDistributed(layers.Lambda(lambda x: effb4(eff_preprocess(x))))(asc_in)
        stats = layers.RepeatVector(T)(layers.Dense(64,activation="relu")(stats_in))
        fused = layers.Concatenate()([pix,asc,stats])
        temporal = layers.Bidirectional(layers.LSTM(256, return_sequences=True))(fused)
        frame_logits = layers.TimeDistributed(layers.Dense(1, activation="sigmoid"), name="frame_logits")(temporal)
        video_pred = layers.Lambda(lambda x: tf.reduce_mean(x, axis=1), name="video_pred")(frame_logits)
        self.model = Model([pix_in,asc_in,stats_in],[video_pred,frame_logits])
        return self.model

    def _temporal_penalty_loss(self, y_true, frame_logits):
        diffs = frame_logits[:,1:,:] - frame_logits[:,:-1,:]
        return tf.reduce_mean(tf.abs(diffs))

    def compile_model(self, lr=1e-4, temporal_loss_weight=0.1):
        bce = tf.keras.losses.BinaryCrossentropy()
        def video_loss(y_true,y_pred): return bce(y_true,y_pred)
        def temporal_loss(y_true,y_pred): return self._temporal_penalty_loss(y_true,y_pred)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(lr),
            loss={"video_pred":video_loss,"frame_logits":temporal_loss},
            loss_weights={"video_pred":1.0,"frame_logits":temporal_loss_weight},
            metrics={"video_pred":[tf.keras.metrics.BinaryAccuracy(),
                                   tf.keras.metrics.Precision(),
                                   tf.keras.metrics.Recall()]}
        )

    def dual_path_generator(self, paths, labels, batch_size=4, augment=False):
        dummy = np.zeros((self.max_frames,1),dtype=np.float32)
        while True:
            combined = list(zip(paths,labels))
            random.shuffle(combined)
            for i in range(0,len(combined),batch_size):
                batch = combined[i:i+batch_size]
                Xp,Xa,Xs,Y=[],[],[],[]
                for vp,lbl in batch:
                    pf,af,stats = self.extract_frames_dual_path(vp)
                    if augment and random.random()>0.5:
                        pf = pf[:, :, ::-1, :]
                        af = af[:, :, ::-1, :]
                    Xp.append(pf.astype("float32"))
                    Xa.append(af.astype("float32"))
                    Xs.append(stats.astype("float32"))
                    Y.append(lbl)
                Xp,Xa,Xs = np.stack(Xp),np.stack(Xa),np.stack(Xs)
                Yv = np.array(Y,dtype=np.float32).reshape(-1,1)
                Yf = np.zeros((len(Y),self.max_frames,1),dtype=np.float32)
                yield [Xp,Xa,Xs],{"video_pred":Yv,"frame_logits":Yf}

# ==============================
# Dataset Loader
# ==============================
def load_dataset(base_dir, test_size=0.2):
    real = glob.glob(os.path.join(base_dir,"real","*.mp4"))
    fake = glob.glob(os.path.join(base_dir,"fake","*.mp4"))
    paths = real+fake
    labels = [1]*len(real)+[0]*len(fake)
    return train_test_split(paths, labels, test_size=test_size, stratify=labels, random_state=42)

# ==============================
# Training
# ==============================
def train(base_dir, epochs=10, batch_size=4):
    train_p,val_p,train_l,val_l = load_dataset(base_dir)
    print(f"Train: {len(train_p)}, Val: {len(val_p)}")

    det = PatentAlignedDeepfakeDetector()
    model = det.build_patent_aligned_model()
    det.compile_model()

    train_gen = det.dual_path_generator(train_p,train_l,batch_size,augment=True)
    val_gen = det.dual_path_generator(val_p,val_l,batch_size,augment=False)

    steps = len(train_p)//batch_size
    val_steps = len(val_p)//batch_size

    cb = [
        callbacks.ModelCheckpoint("deepfake_b4.h5", save_best_only=True, monitor="val_video_pred_accuracy"),
        callbacks.EarlyStopping(monitor="val_video_pred_accuracy", patience=3, restore_best_weights=True)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        steps_per_epoch=steps,
        validation_steps=val_steps,
        callbacks=cb,
        workers=2,
        use_multiprocessing=True
    )
    return det,history

# ==============================
# Run (Colab)
# ==============================
# Example:
# base_dir should have two dirs: "real/" and "fake/" with videos
# base_dir = "/content/deepfake_dataset"
# detector, hist = train(base_dir, epochs=10, batch_size=4)
