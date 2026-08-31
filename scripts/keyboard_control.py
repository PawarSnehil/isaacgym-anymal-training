import inputs

print("Press 'w' to move forward, 's' to move backward, or 'q' to quit.")

while True:
    events = inputs.get_key()
    for event in events:
        if event.ev_type == 'Key':
            if event.ev_code == 'KEY_W':
                print("Moving forward...")
            elif event.ev_code == 'KEY_S':
                print("Moving backward...")
            elif event.ev_code == 'KEY_Q':
                print("Quitting...")
                exit()