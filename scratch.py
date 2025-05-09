import os 

logs = os.listdir("./key_log")
count = 0
logs = [log for log in logs if log[0] != "."]
for key_log in logs:
    with open(os.path.join("./key_log", key_log)) as f:
        lines = f.readlines()
        count += sum([line.count("release") for line in lines])

print("Recorded " + str(count) + " key triggers")

import dataset

d = dataset.Dataset("./capture_preprop", "./key_log_preprop", batch_size=8)
for video_batch, key_log_batch in d.batched_data.take(1):
    print("Video batch shape:", video_batch.shape)
    print("Key log batch shape:", key_log_batch.shape)
    print("Video dtype:", video_batch.dtype)
    print("Key log dtype:", key_log_batch.dtype)


arr = [float('inf') for _ in range(1342177280)] # 10GB