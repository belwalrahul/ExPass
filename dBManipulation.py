import os

path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "facedB")
dirList = os.listdir(path)

startw = '7_Parth_'
extention = '.jpg'
counter = 1

for file in dirList:
    if file.startswith( startw ):
        newName = startw + str(counter) + extention
        print( newName )
        os.rename( os.path.join(path, file), os.path.join(path, newName) )
        counter += 1
