from sympy.printing.pretty.pretty_symbology import line_width
from ultralytics import YOLO

# Load the trained model
model = YOLO('C:/Users/Fisher/PycharmProjects/yolo-training/runs/detect/train31/weights/best.pt')  # Replace with the path to your trained model

# Run the model on a video
results = model.predict(source='C:/Users/Fisher/Desktop/val/jett-ascent-1.mkv',  # Path to the input video
                        conf=0.7,
                        save=True,  # Save the output video
                        save_dir='C:/Users/Fisher/Desktop/testy',
                        show=True,
                        line_width=1)  # Display the video while processing