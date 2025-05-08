import os 

logs = os.listdir("./key_log")
count = 0
logs = [log for log in logs if log[0] != "."]
for key_log in logs:
    with open(os.path.join("./key_log", key_log)) as f:
        lines = f.readlines()
        count += sum([line.count("release") for line in lines])

print("Recorded " + str(count) + " key triggers")