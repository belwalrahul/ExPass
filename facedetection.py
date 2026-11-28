import os
import cv2
import time
import numpy as np

recognizer = cv2.face.LBPHFaceRecognizer_create()
# Work from the folder this script lives in, on any computer.
path = os.path.dirname(os.path.abspath(__file__))
face_dir = os.path.join(path, "facedB")
names_file = os.path.join(path, "namesdB.txt")
face_cascade = cv2.CascadeClassifier(os.path.join(path, "haarcascade_frontalface_default.xml"))
# names = ["", "Rahul Belwal", "Tushar Sharma", "SDJ", "Belu", "Tanmay", "Gargi"]
names = open(names_file, "r").read().split(",")
print(names)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def face_images():
    """Training images only, named like 1_Rahul_3.jpg (skips readme.md etc.)."""
    files = []
    for item in os.listdir(face_dir):
        parts = item.split("_")
        if item.lower().endswith(IMAGE_EXTENSIONS) and len(parts) >= 3 and parts[0].isdigit():
            files.append(item)
    return files


def readdB():
    dirlist = face_images()

    images = []
    labels = []
    for item in dirlist:
        img = cv2.imread(os.path.join(face_dir, item), 0)
        if img is None:
            continue
        images.append(img)
        labels.append(int(item.split('_')[0]))

    return images, labels

def capPics():
    _, labels = readdB()
    max_label = 0 if (len(labels) == 0) else max(labels)
    cntr1 = 0

    name = input('Your Name ---> ')
    exist = False
    list_dB = face_images()

    for image in list_dB:
        userName = image.split("_")[1]
        if name == userName:
            print(userName + " you already there")
            max_label = names.index(name) - 1
            cntr1 = cntr1 if ( cntr1 > int(image.split("_")[2][:-4])) else int(image.split("_")[2][:-4])
            exist = True
            print(image)
        print(userName)

    if not exist:
        names.append(name)
        open(names_file, "a").write("," + name)


    print(len(labels))
    # vid = cv2.VideoCapture("")
    vid = cv2.VideoCapture(0)
    last_face = None
    while True:
        ok, frame = vid.read()
        if not ok:
            print('Could not read from the camera.')
            vid.release()
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(frame, 1.2, 5)
        last_face = None

        for (x, y, w, h) in faces:
            last_face = (x, y, w, h)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)

        cv2.imshow('camera', frame)
        k = cv2.waitKey(1)
        if k == 27:
            cv2.destroyAllWindows()
            vid.release()
            welcome()
            break
        elif k == ord('c'):
            if last_face is None:
                print('No face in view, nothing saved.')
                continue
            (x, y, w, h) = last_face
            cntr1 = cntr1 + 1
            cv2.imwrite(os.path.join(face_dir, str(max_label+1) +'_'+ name +'_'+ str(cntr1) +'.jpg'), gray[y:y+h, x:x+w])


def training():
    images, labels = readdB()

    #test
    for i in labels:
        print(i)
        
    if not images:
        print('No training images yet. Capture some photos first.')
        return False
    recognizer.train(images, np.array(labels))
    return True


def prediction():

    prev_frame_time = 0
    new_frame_time = 0
    vid = cv2.VideoCapture(0)
    while True:
        guessed_label = str(0)
        #frame = cv2.imread("")
        #frame = cv2.resize(frame, (0,0), fx=0.5, fy=0.5)

        ok, frame = vid.read()
        if not ok:
            print('Could not read from the camera.')
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        img = None

        (xx, yy, ww, hh) = (0, 0, 0, 0)
        faces = face_cascade.detectMultiScale(frame)
        for (x, y, w, h) in faces:
            (xx, yy, ww, hh) = (x, y, w, h)
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 255, 0), 2)
            img = gray[y:y+h, x:x+w]

        new_frame_time = time.time()
        elapsed = new_frame_time - prev_frame_time
        fps = 1/elapsed if elapsed > 0 else 0
        prev_frame_time = new_frame_time

        fps = int(fps)
        fps = str(fps)
        cv2.putText(frame, fps, (7, 70), cv2.FONT_HERSHEY_PLAIN, 1.7, (100, 255, 0), 3, cv2.LINE_AA)

        if img is not None:
            guessed_label, confidence = recognizer.predict(img)
            label_text = names[guessed_label] if 0 <= guessed_label < len(names) else 'Unknown'
            print(label_text)
            print(confidence)
        else:
            label_text = 'No face'
        """
        if guessed_label == actual_label:
            print('Face is Correctly Recognized as '+ gussed_label +'with confidence'+ confidence +'.')
        else:
            print('Face is not Recognized!!!!')
        """
        cv2.putText(frame, label_text, (xx, max(yy-5, 20)), cv2.FONT_HERSHEY_PLAIN, 1.7, (0, 255, 0), 2)

        cv2.imshow('frame', frame)
        k = cv2.waitKey(1)
        if k == 27:
            cv2.destroyAllWindows()
            vid.release()
            break

    welcome()
        

def recog():
    if training():
        prediction()
    else:
        welcome()

def welcome():
    print('Menu : ')
    print('  1. Capture Photos')
    print('  2. Run Recognizer')
    ch = int(input('\nYour choice ---> '))

    if ch == 1:
        capPics()
    elif ch == 2:
        recog()
    else:
        print('Wrong Choice!!!!')


if __name__ == '__main__':
    welcome()
