import mediapipe as mp
print("MediaPipe OK:", hasattr(mp, 'solutions'))
mp_face_mesh = mp.solutions.face_mesh
print("FaceMesh OK!")
