"""Non-activating, per-pixel alpha candidate strip for Windows."""
import ctypes as c
from ctypes import wintypes as w
from PIL import Image, ImageDraw, ImageFont, ImageFilter

gdi = c.WinDLL('gdi32')
gdi.CreateCompatibleDC.restype = w.HDC
gdi.CreateDIBSection.restype = w.HANDLE
gdi.SelectObject.restype = w.HANDLE
user = c.WinDLL('user32')


THEMES = [
    # 0: 松绿 (Fluent Teal)
    dict(bg='#fcfdfc', fg='#1a2421', sel='#ebf4f0', accent='#0f7b6c',
         muted='#6b7874', sel_muted='#3d6359', border=(20, 40, 35, 24)),
    # 1: 晴蓝 (Fluent Blue)
    dict(bg='#fcfcfd', fg='#1b212c', sel='#edf3fb', accent='#0067c0',
         muted='#687385', sel_muted='#3d5a80', border=(20, 32, 56, 24)),
    # 2: 墨黑 (Fluent Dark)
    dict(bg='#2c2c2c', fg='#f3f3f3', sel='#383c42', accent='#60cdff',
         muted='#9d9d9d', sel_muted='#c2d6e6', border=(255, 255, 255, 22)),
]


def render(words, selected, dpi=96, probabilities=None, style=None):
    style = style or {}
    theme = THEMES[style.get('theme', 0)]
    radius = style.get('radius', 9)
    scale = dpi / 96

    def px(n):
        return round(n * scale * 3)

    font = ImageFont.truetype(['msyh.ttc', 'simsun.ttc', 'simhei.ttf'][style.get('font', 0)], px(14))
    number_font = ImageFont.truetype('segoeui.ttf', px(13))
    number_bold = ImageFont.truetype('seguisb.ttf', px(13))
    percent_font = ImageFont.truetype('segoeui.ttf', px(11.5))

    pad_x, pad_top, pad_bot = 14, 10, 16
    row_h, inner_y = 31, 6
    text_max = max((font.getlength(s) for s in words), default=0)
    width = round(max(px(156), px(pad_x * 2 + 52) + text_max) / 3)
    if probabilities is not None:
        width += round(50 * scale)

    card_bottom = pad_top + inner_y * 2 + row_h * len(words)
    height = round((card_bottom + pad_bot) * scale)
    canvas = Image.new('RGBA', (width * 3, height * 3))
    box = (px(pad_x), px(pad_top), width * 3 - px(pad_x) - 1, px(card_bottom) - 1)

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle((box[0], box[1] + px(1), box[2], box[3] + px(2)), px(radius), fill=(0, 0, 0, 16))
    draw.rounded_rectangle((box[0], box[1] + px(3), box[2], box[3] + px(5)), px(radius), fill=(0, 0, 0, 30))
    canvas = canvas.filter(ImageFilter.GaussianBlur(px(4.5)))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(box, px(radius), fill=theme['bg'], outline=theme['border'], width=max(1, px(0.8)))

    for i, word in enumerate(words):
        y = pad_top + inner_y + row_h * i + row_h / 2
        is_sel = i == selected
        if is_sel:
            pill = (box[0] + px(5), px(y - 13.5), box[2] - px(5), px(y + 13.5))
            draw.rounded_rectangle(pill, px(min(radius, 6)), fill=theme['sel'])
            bar = (box[0] + px(6), px(y - 7.5), box[0] + px(9), px(y + 7.5))
            draw.rounded_rectangle(bar, px(1.5), fill=theme['accent'])

        draw.text(
            (box[0] + px(20), px(y)),
            str(i + 1),
            font=number_bold if is_sel else number_font,
            fill=theme['accent'] if is_sel else theme['muted'],
            anchor='mm',
        )
        draw.text((box[0] + px(35), px(y)), word, font=font, fill=theme['fg'], anchor='lm')

        if probabilities is not None:
            p = probabilities[i]
            value = p if isinstance(p, str) else '<0.1%' if 0 < p < .001 else f'{p:.1%}'
            draw.text(
                (box[2] - px(14), px(y)),
                value,
                font=percent_font,
                fill=theme['sel_muted'] if is_sel else theme['muted'],
                anchor='rm',
            )

    if style.get('opacity', 100) < 100:
        canvas.putalpha(canvas.getchannel('A').point(lambda x: round(x * style['opacity'] / 100)))
    return canvas.resize((width, height), Image.Resampling.LANCZOS)


def paint(hwnd, image, x, y):
    width,height = image.size
    header = (c.c_int32*10)(40,width,-height,0x00200001)
    bits = c.c_void_p()
    dc = w.HDC(gdi.CreateCompatibleDC(None))
    bitmap = w.HANDLE(gdi.CreateDIBSection(dc,header,0,c.byref(bits),None,0))
    if not bits.value:
        gdi.DeleteDC(dc)
        raise c.WinError()
    old = w.HANDLE(gdi.SelectObject(dc,bitmap))
    try:
        raw = image.convert('RGBa').tobytes('raw','BGRa')
        c.memmove(bits,raw,len(raw))
        blend = (c.c_ubyte*4)(0,0,255,1)
        return user.UpdateLayeredWindow(hwnd,None,c.byref(w.POINT(x,y)),
            c.byref(w.SIZE(width,height)),dc,c.byref(w.POINT()),0,blend,2)
    finally:
        gdi.SelectObject(dc,old)
        gdi.DeleteObject(bitmap)
        gdi.DeleteDC(dc)
