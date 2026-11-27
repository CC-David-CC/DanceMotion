"""Encode a rendered PNG using the live sender canvas settings."""
import base64


def encode_phone_frame(browser, source):
    image = browser.execute_async_script("""
        const [png, done] = arguments;
        const img = new Image();
        img.onload = () => {
            const canvas = document.createElement('canvas');
            const scale = Math.min(1,480/Math.max(img.width,img.height));
            canvas.width = Math.round(img.width*scale);
            canvas.height = Math.round(img.height*scale);
            canvas.getContext('2d').drawImage(img,0,0,canvas.width,canvas.height);
            done(canvas.toDataURL('image/jpeg',0.75).split(',')[1]);
        };
        img.src = 'data:image/png;base64,'+png;
    """, base64.b64encode(source.read_bytes()).decode())
    return base64.b64decode(image)
