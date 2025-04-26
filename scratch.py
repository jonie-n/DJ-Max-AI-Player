import os 

logs = os.listdir("./key_log")
count = 0
for key_log in logs:
    with open(os.path.join("./key_log", key_log)) as f:
        line = f.readline()
        while line != "":
            count += line.count("press")
            line = f.readline()

print(count)