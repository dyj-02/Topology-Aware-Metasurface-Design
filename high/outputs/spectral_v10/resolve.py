from refine import *
grid.update({
 'long48':(48,4,896,3.5,'contact'),
 'long32':(32,6,896,3.5,'contact'),
 'pure48':(48,4,704,3.4,'contact'),
 'plus48':(48,4,704,3.6,'contact'),
 'long64':(64,3,896,3.5,'contact')
})
configs.update(grid)
if __name__=='__main__':
    if sys.argv[1]=='screen':sweep(sys.argv[2:])
    else:build(sys.argv[2:])
