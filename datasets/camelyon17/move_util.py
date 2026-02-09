import pandas as pd
import shutil
import glob


df = pd.read_csv('labels.csv')
dct = dict()
for index, row in df.iterrows():
    dct[row['slide']] = row['label']
slides = glob.glob('single/images/patient*')
#slides = glob.glob('single/images/1_tumor/*') + glob.glob('single/images/0_normal/*')
tumor_count = 0
normal_count = 0
for slide in slides:
    src = slide
    slide_name = slide.split('/')[-1]
    dst = '/'.join(slide.split('/')[:-1] + [dct[slide_name], slide_name])
    if 'tumor' in dct[slide_name]:
        tumor_count += 1
    else:
        normal_count += 1
    #dst = '/'.join(slide.split('/')[: -2] + [slide_name])
    print(f'src: {src}\ndst: {dst}\n')
    shutil.move(src, dst)
print(f'nomal count: {normal_count}\ntumor count: {tumor_count}')
