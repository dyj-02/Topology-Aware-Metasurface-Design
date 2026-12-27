from resolve import *
# Wider effective range of the polynomial projection, with two spatial discretizations.
grid.update({'focus':(48,4,1536,3.54,'contact'),
             'focus64':(64,3,1280,3.54,'contact'),
             'link':(48,4,1024,3.54,'axis'),
             'soft':(48,4,1024,3.54,'wider')})
configs.update(grid)
if __name__=='__main__':
    if sys.argv[1]=='screen':
        sweep(sys.argv[2:])
    else:
        build(sys.argv[2:])
