# cv_final

Computer Vision CSCI 1430 Final Project

Structure:
capture.py -> records screen and raw keyboard inputs
preprocess.py -> preprocess screen recordings and keyboard logs
dataset.py -> turns preprocessed data into dataset for training
model.py -> neural network, training and testing
play.py -> runs the neural network, interacts with the game

Dev Notes:
Apr 24 (Lixing)
finished capture.py. Started writing function definition for
preprocess.py. Need to record more data.

        Note: current video resolution is 960x544, can consider reducing it by
        half to speed up neural network. We can also consider cropping the
        video since we only need the center track...but in some cases the
        track is not in the middle, like in the calibration page

        Note: since this is gonna be real-time inference of neural networks,
        we really really need LOW LATENCY. An RNN is not very computational
        heavy compared to a CNN. We can consider using something like ResNet-50
        or ones with less depth to speed things up.

    Apr 25 (Lixing)
        Added "s" command to capture.py, which stops recording and does not
        save any data. Reduced video resolution to 480x272 (half of original).
        Added more data.

        Note: I'm concerned that I might screw up the model since I cannot play
        the game perfectly.. Maybe we can address this by processing the data
        in some way?

    Apr 26 (Lixing)
        Started implementing preprocess.py. Implemented 1) key mapping that
        turns every relevant key into an integer index 2) key_log array
        conversion and visualization that encodes every key_log with an
        array of shape (total_frame_count, 6). Improved documentations.

    Apr 27 (Lixing)
        Added more data. Bug fixes for preprocess.py

    May 1 (Jonie)
        Finished preprocess.py (added validation and trim_video)
        Implemented validation() so key logs have matching key press/release pairs.
        Created trim_video() to trim videos and sync them with key logs.
        Helped make preprocessed data usable for for model training.

    May 1 (Lixing)
        Adjustments and fixes for preprocess.py. In capture.py, further reduced
        video size to 128x224, excluding everything other than the tracks in the
        middle in gameplay. To mediate videos already collected, preprocess.py
        trim_video() automatically crops video frames before saving the video.
        Added more data. Cleaned a lot lot data.

    May 6 (Lixing)
        Added more data. Finished dataset.py, which defines a Dataset
        class and uses tf.data.Dataset. When calling model.fit(), we can do:

            dataset = Dataset(capture_path, key_log_path, batch_size=8)
            model.fit(dataset.batched_data, epoch=60)
        or
            model.fit(dataset.data, epoch=60)

        when batch_size is not specified.

        When batch_size is not specified, it defaults to not using batching.
        Otherwise, videos and key_logs in the same batch are padded to the
        largest duration. Padding value is 0.
        Each data point in the Dataset.data is a tuple (video_arr, key_log),
        video_arr.shape == (None, 224, 128, 3), and key_log.shape == (None, 6).
        video_arr is stored as float32, values between 0 and 1, and key_log
        is stored as int32, values are either 0 or 1.

        Note: remeber to use Masking() layer in RNN model!

    May 9 (Jonie)
        Wrote and finalized play.py.

        play.py: loads the trained model and runs real-time gameplay. The file uses screen capture and simulates key presses.
            Implemented Player class with methods: get_loaded_model(), preprocess_frame(), update_keys(), release_keys(), and play().
        Player class with modular methods:
            get_loaded_model(): loads the trained model.
            preprocess_frame(): captures and processes frames.
            update_keys(): simulates key presses based on model output probabilities.
            release_keys(): releases all currently pressed keys.
            play(): main game loop. Loads the model, captures screen input, and simulate gameplay using key in real time.

    May 9 (Tiffany)
        finished writing, training, and testing the model

        Split the original model.py into three separate files for better readability and modularity
        model.py: Contains the definition of the DJMaxModel
            includes the neural network architecture, including CNN feature extractor (ResNet18), RNN sequence model (GRU by default), and fully connected output layers.
        train.py:
            Implements the training loop for the model, including loss calculation,  backpropagation, and optimization.
            Saves the model checkpoint at each epoch for later use

            Also has some data processing (which may be redundant with preprocessing code)
            VideoDataset class handles the video and label data processing:
            - Loads preprocessed videos and key logs.
            - Resizes video frames to a smaller resolution (112x64) for faster processing.
            - Converts the video and label arrays to tensors for training.
        test.py:
            Contains functions and scripts for evaluating the trained model on a test dataset.

    May 9 (Jonie)
        Looked over model.py, ran the model test to generate result graphs for the poster.
        Updated main method in test_model to make sure we are able to create .npy files from video files.

        Updated play.py from using TensorFlow to PyTorch for consistency with the model and training.

    May 9 (Lixing)
        Since we switched to torch, I rewrote dataset.py, expanding
        VideoDataset() for torch API and so the model can train from the whole
        dataset instead of just 1 video.
        Adjusted train.py so we can use Apple MPS for training.
