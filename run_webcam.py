import torch
import cv2
import numpy as np
from cenet import CENet
from nrm import mask_to_boxes, nrm_merge

model = CENet()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))   # your trained weights
model.eval()

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret: break

    inp = cv2.resize(frame, (256,256))
    inp_t = torch.from_numpy(inp).permute(2,0,1).unsqueeze(0).float()/255.

    with torch.no_grad():
        pred = model(inp_t).sigmoid().squeeze().numpy()

    mask = (pred > 0.5).astype(np.uint8)
    boxes = mask_to_boxes(mask)
    boxes = nrm_merge(boxes)

    # Draw boxes
    for x1,y1,x2,y2 in boxes:
        cv2.rectangle(frame, (x1*3,y1*3), (x2*3,y2*3), (0,255,0), 2)

    cv2.imshow("SMOD Blind Assist", frame)
    if cv2.waitKey(1) == ord('q'): break

cap.release()
cv2.destroyAllWindows()
