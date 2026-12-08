import os
src = '/root/dsgg-data/ag/frames'; dst = '/root/ag/frames'
n = 0
for v in os.listdir(src):
    os.makedirs(os.path.join(dst, v), exist_ok=True)
    for f in os.listdir(os.path.join(src, v)):
        if f.endswith('.jpg'):
            l = os.path.join(dst, v, f[:-4] + '.png')
            if not os.path.lexists(l):
                os.symlink(os.path.join(src, v, f), l); n += 1
print('links', n)
