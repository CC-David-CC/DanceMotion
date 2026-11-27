from PIL import Image, ImageDraw


def write_frames(ff,runs,side):
    for i in range(len(runs[0])):
        im=Image.new('RGB',(960,340),'#10191f')
        d=ImageDraw.Draw(im)
        for k,seq in enumerate(runs):
            q=seq[i]
            center=120+240*k
            x=center+120*(q[:,0]-seq[0,0,0])
            y=296-120*q[:,1]
            pts=list(zip(x,y))
            d.line((center-90,y[15],center+90,y[15]), fill='#75868a')
            for chain in [(10,7,4,1,0,2,5,8,11),(0,3,6,9,12,15),(21,19,17,9),(9,16,18,20)]:
                d.line([pts[n] for n in chain],fill='#ffad58' if (side=='left' and chain[-1]==20) or (side=='right' and chain[0]==21) else '#87d3cb',width=4)
            title=('Smaller','Larger')[k//2]+' / '+('Original','Head-relative')[k%2]
            d.text((center-108,10),title,fill='white')
            d.text((center-108,310),f'{side} raise | {i/50:.2f} s',fill='white')
        ff.stdin.write(im.tobytes())
