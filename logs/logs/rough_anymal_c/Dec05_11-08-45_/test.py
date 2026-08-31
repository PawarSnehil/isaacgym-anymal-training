import tensorflow as tf
import os

# Path to the TensorBoard log file
log_file_path = "events.out.tfevents.1733377126.omen.7332.0"  # Assuming you're in the log directory

def extract_event_names(log_file):
    try:
        # Check if the file exists
        if not os.path.isfile(log_file):
            raise FileNotFoundError(f"Log file {log_file} not found!")

        # Set to store unique event names (tags)
        event_names = set()

        # Iterate through the TensorBoard log events
        for event in tf.compat.v1.train.summary_iterator(log_file):
            for value in event.summary.value:
                # Collect unique tags (event names)
                event_names.add(value.tag)

        # Print all unique event names (tags)
        print("Event names (tags) found in the log file:")
        for event_name in sorted(event_names):
            print(event_name)

    except Exception as e:
        print(f"Error: {e}")

# Extract and print the event names
extract_event_names(log_file_path)
