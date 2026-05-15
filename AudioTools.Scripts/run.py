from os import listdir

from rvc_trainer import train_rvc

files = listdir(r'C:\Users\evermodern\Documents\tacksad_samples_vocals')
result = train_rvc(list(filter(lambda f: f.endswith('.wav'), files)), 'slava_full')

print ('Training result:', result)