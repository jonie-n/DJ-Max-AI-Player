# cv_final
Computer Vision CSCI 1430 Final Project

Structure:
    capture.py -> records screen and raw keyboard inputs
    preprocess.py -> preprocess screen recordings and keyboard logs
    database.py -> turns preprocessed data into database for training 
    model.py -> neural network, training and testing
    play.py -> runs the neural network, interacts with the game


Dev Notes:
    Apr 25 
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

        Note: we need a working prototype by May 4!! presentation is on May 12!

