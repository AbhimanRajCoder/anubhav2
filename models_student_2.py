import json
import os

FILE_NAME = "study_sessions.json"

def loadSession():
    if not os.path.exists(FILE_NAME):
        return []

    with open(FILE_NAME, "r") as file:
        return json.load(file)
def clearAllSession():
    saveSession([])

def saveSession(data):
    with open(FILE_NAME, "w") as file:
        json.dump(data, file, indent=4)
