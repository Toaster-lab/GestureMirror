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
from SAM_optimizer import SAMClassification

HERE = os.path.dirname(os.path.abspath(__file__))
key_to_number_label = {
    'closed' : 0,
    'open' : 1
}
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
    if percent <= 0.35:  # I want it rather when it is unsure to be open then closed
        hand_state = 0
    else:
        hand_state = 1
    return bool(hand_state)

def saving_tensor(key, activation_key, label, tensor, new_tensors) -> None:
    if not label in key_to_number_label:
        print('Label invalid')
    else:
        key_value = key_to_number_label[label]
        if key == ord(activation_key) or key == ord(activation_key.upper()):
            if tensor is None:
                print('No hand detected')
            else:
                tensor = torch.cat((tensor.flatten(), torch.tensor([key_value])))
                new_tensors.append(tensor)
                print(f"Saved successfully! : {label}")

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
    cap = cv.VideoCapture(0)  # CAMERA INDEX, MAYBE NEED TO CHANGE
    if not cap.isOpened():
        raise RuntimeError('Cam could not open')
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path = pretrained_model),
        num_hands = 1 #changed to one because it bugged before and for my hand I only need one
    )
    return cap, options

def setting_serial(serial_port):
    esp = None
    #esp = serial.Serial(serial_port, 115200, timeout=2)
    time.sleep(3)
    print("Serial opened")
    return esp

def draw_hand(frame, result) -> None:
    height, width, _ = frame.shape
    for hand_index, hand in enumerate(result.hand_landmarks):
        handeness = result.handedness[hand_index][0]
        handeness_string = str(handeness.category_name).lower()
        cv.putText(
            frame, handeness_string, (20, 60),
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
    model = load_model(os.path.join(HERE, 'models', 'modelSAM.pth'))
    pretrained_model_path = os.path.join(HERE, 'models', 'hand_landmarker.task')
    file_name = os.path.join(HERE, 'data', 'tensor.pt')
    loaded_tensor, new_tensors = load_tensors(file_name)
    esp = setting_serial('COM9')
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
                saving_tensor(key,'x','open',tensor,new_tensors)
                saving_tensor(key,'z','closed',tensor,new_tensors)
                if key == ord("q") or key == ord('Q'):
                    #esp.write(b'OPEN\n')
                    print('sent open')
                    break
                if key == ord("c") or key == ord("C"):
                    mirroring_gesture = not mirroring_gesture
                    if mirroring_gesture:
                        print("Mirroring toggled: ON")
                    else:
                        print("Mirroring toggled: OFF")
                # personsHand_open is None until a hand was seen
                if mirroring_gesture and personsHand_open is not None:
                    if personsHand_open != roboticHand_open:
                        if personsHand_open:
                            #esp.write(b'OPEN\n')
                            print('sent open')
                        else:
                            #esp.write(b'CLOSED\n')
                            print('sent closed')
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
