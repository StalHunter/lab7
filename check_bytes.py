with open('classifier/rules.py', 'rb') as f:
    content = f.read(500)
    print('Raw bytes (first 500):')
    for i, b in enumerate(content):
        print(f'{i:3d}: {b:02x} ({chr(b) if 32 <= b < 127 else "."})')