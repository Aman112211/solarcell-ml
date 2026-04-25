import time
import threading
import keyboard  # requires installation

running = True

def press_enter():
    global running
    while running:
        keyboard.press_and_release('enter')
        time.sleep(5)

def stop_program():
    global running
    keyboard.wait('s')  # waits until 's' is pressed
    running = False
    print("\nProgram stopped.")

# Start threads
thread1 = threading.Thread(target=press_enter)
thread2 = threading.Thread(target=stop_program)

thread1.start()
thread2.start()

thread1.join()
thread2.join()