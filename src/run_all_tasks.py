import subprocess

tasks = ['quantum_circuit', 'qrc_circuit', 'mackey_glass']

for task in tasks:
    print(f"\n{'='*50}")
    print(f"Running task: {task}")
    print(f"{'='*50}\n")
    subprocess.run(['python', 'src/main.py', '-t', task])