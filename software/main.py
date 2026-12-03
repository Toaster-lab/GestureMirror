# Pipeline: load saved tensors -> open camera -> predict open / closed -> mirror gesture -> save tensor with label on keypress
# Keys: x=open, z=closed, c=toggle mirroring, q = quit and write file

#dependecies:
#pretrained model used: https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/index#models
import torch
import cv2 as cv
import mediapipe as mp
import os
import serial
import time
from mediapipe.tasks.python.vision import HandLandmarksConnections
from sam_optimizer import SAMClassification

# Variables:
SERIAL_PORT : str = 'COM9'
CAMERA_INDEX : int = 0
OPEN_TRESHHOLD : int = 0.35
USING_ESP32 : bool = False

def load_model(model_path) -> SAMClassification:
    model = SAMClassification()
    model.load_state_dict(torch.load(model_path, weights_only=True))
    model.eval()
    print('loaded succesfully')
    return model

def write_text(text,frame) -> None:
    cv.putText(
        frame, text, (20,40),
        cv.FONT_HERSHEY_PLAIN,1,
        (0,0,255),3)

def predict(model, tensor) -> bool:
    if not tensor.shape == (1, 63):
        raise AssertionError('Tensor wrong shape')
    with torch.no_grad():
        predicition = model(tensor)
        percent = predicition.sigmoid()
    if percent <= OPEN_TRESHHOLD:# I want it rather when it is unsure to be open then closed
        hand_state = 0
    else:
        hand_state = 1
    return bool(hand_state)

def load_tensors(file_name):
    if not os.path.exists(file_name) or os.path.getsize(file_name) == 0: #Is file empty??
        example_tensor = torch.tensor([])
        print('Empty file')
        loaded_tensor = torch.reshape(example_tensor, (0,64)) #loading empty tensor with right shape
    else:
        loaded_tensor = torch.load(file_name, weights_only=True)
        print('tensors loaded')
    new_tensors = []
    return loaded_tensor, new_tensors

def saving_coordinates(result) -> torch.Tensor | None:
    tensor  = None
    for hand in result.hand_landmarks:
        coordiante = []
        for landmark in hand:
            coordiante.extend([
                landmark.x,
                landmark.y,
                landmark.z
                ])
        tensor = torch.tensor(coordiante, dtype=torch.float32)
        tensor = tensor.unsqueeze(0)
    return tensor

def start_capture(pretrained_model):
    cap = cv.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError('Cam could not open')
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path = pretrained_model),
        num_hands = 1 #changed to one because it bugged before and for my hand I only need one
    )
    return cap, options

def setting_serial(serial_port):
    if USING_ESP32 == True:
        esp = serial.Serial(serial_port, 115200, timeout=2)
        time.sleep(3)
        print("Serial opened")
    else:
        esp = None
        print("ESP32 NOT USED")
    return esp

def draw_hand(frame, result) -> None:
    height, width, _ = frame.shape
    for hand_index, hand in enumerate(result.hand_landmarks):
        handeness = str(result.handedness[hand_index][0].category_name).lower()
        cv.putText(
            frame, handeness, (20, 60),
            cv.FONT_HERSHEY_PLAIN,1,
            (22,0,255),3)
        points = []
        for landmark in hand:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            points.append((x,y))
        for connection in HandLandmarksConnections.HAND_CONNECTIONS:
            cv.line(frame, points[connection.start],
                    points[connection.end], (0, 255, 0), 2)
        for i, (x, y) in enumerate(points):
            cv.circle(frame, (x, y), 5, (0,0,255), -1)
            cv.putText(
                frame, str(i), (x + 5, y - 5),
                cv.FONT_HERSHEY_PLAIN, 0.3,
                (255,255,255),1)

def main() -> None:
    #loading paths
    model_path = r'software\models\model_sam.pth'
    pretrained_model_path = r'software\models\hand_landmarker.task'
    file_name = r'software\data\tensor.pt'
    # loading model
    model = load_model(model_path=model_path)
    # loading tensors
    loaded_tensor, new_tensors = load_tensors(file_name)
    esp = setting_serial(SERIAL_PORT)
    cap, options = start_capture(pretrained_model_path)

    roboticHand_open : bool = True
    mirroring_gesture : bool = False
    personsHand_open = None

    try:
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                # camera filter
                rgb_image = cv.cvtColor(frame, cv.COLOR_BGR2RGB) # needs to be RGB

                # converting to mediapipe image
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_image
                    )
                result = landmarker.detect(mp_image)
                draw_hand(frame, result)
                tensor = saving_coordinates(result)

                if tensor is not None:
                    personsHand_open = predict(model, tensor)
                    if personsHand_open:
                        write_text("open", frame)
                    else:
                        write_text("closed", frame)
                cv.imshow("Hand Classification", frame)

                key = cv.waitKey(1)
                if key ==ord('x') or key == ord('X'):
                    if tensor is None:
                        print('No hand detected')
                    else:
                        tensor = tensor.flatten()
                        tensor = torch.cat((tensor, torch.tensor([1.0]))) # we are adding a one, so we can say it f. e. a open hand
                        new_tensors.append(tensor)
                        print("Saved successfully! : open hand")
                        print(tensor.shape) # expected: 64 - true - this is just for making sure everything aright
                if key ==ord('z') or key==ord('Z'):
                    if tensor is None:
                        print('No hand detected')
                    else:
                        tensor = tensor.flatten()
                        tensor = torch.cat((tensor, torch.tensor([0.0]))) # we are adding a zero, so we can say it f. e. a closed hand
                        new_tensors.append(tensor)
                        print("Saved successfully! : closed hand")
                        print(tensor.shape) # expected: 64 - true
                if key == ord("q") or key == ord('Q'):
                    if USING_ESP32 == True:
                        esp.write(b'OPEN\n')
                        print('sent open')
                    print("quit")
                    break
                if key == ord("c") or key == ord("C"):
                    mirroring_gesture = not mirroring_gesture
                    if mirroring_gesture:
                        print("Mirroring toggled: ON")
                    else:
                        print("Mirroring toggled: OFF")
                    print(f'ESP32 connected: {USING_ESP32}')
                # personsHand_open is None until a hand was seen
                if mirroring_gesture and personsHand_open is not None:
                    if personsHand_open != roboticHand_open:
                        if personsHand_open:
                            if USING_ESP32 == True:
                                esp.write(b'OPEN\n')
                                print('sent open')
                            else:
                                print("ESP NOT CONNECTED: Nothing is mirrored")
                        else:
                            if USING_ESP32 == True:
                                esp.write(b'CLOSED\n')
                                print('sent closed')
                            else:
                                print("ESP NOT CONNECTED: nothing is mirrored")
                        roboticHand_open = personsHand_open

    finally:
        cap.release()
        cv.destroyAllWindows()
        if esp is not None:
            esp.close()

        # torch.save overwrites the file, so we concatenate the old tensors with the new ones
        if new_tensors:
            saved_tensors = torch.stack(new_tensors)
            if not loaded_tensor.numel() == 0:
                loaded_tensor = loaded_tensor.reshape(-1, 64)
                saved_tensors = torch.cat((loaded_tensor, saved_tensors), dim=0)
            torch.save(saved_tensors, file_name)
            print('saved successfully')


if __name__ == "__main__":
    main()
