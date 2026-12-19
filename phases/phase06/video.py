"""Check the offline interactive page and record deterministic frames in Edge."""
import re
import sys
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright
from phases.paths import PHASE06

WIDTH,HEIGHT,FPS=1600,900,24
URL=(PHASE06 / 'demo/phase6.html').resolve().as_uri()


def check(page):
    errors=[]
    page.on('pageerror',lambda exc: errors.append(str(exc)))
    page.goto(URL)
    page.wait_for_function('current>100')
    page.click('#toggle')
    t=page.evaluate('current')
    page.wait_for_timeout(100)
    assert page.evaluate('!play && current')==t
    page.click('#next')
    assert page.evaluate('current')==t+1
    page.click('#prev')
    assert page.evaluate('current')==t
    assert page.locator('.pin').count()==30 and page.locator('.sched').count()==3
    page.click('.pin:nth-child(9)')
    assert page.evaluate('focus && probe===8')
    page.select_option('#who','6')
    page.evaluate('seek(820)')
    assert 'BS C' in page.inner_text('#serving')
    page.click('#next')
    assert 'BS B' in page.inner_text('#serving')
    for mode,kind in [('single','1 × 2 SIMO'),('local','8 × 2 MIMO'),('joint','8 × 2 MIMO')]:
        page.click('#'+mode)
        assert page.inner_text('#load')==kind
        assert page.evaluate('current')==821
        assert page.locator('#beams g').count()==3
        assert page.get_attribute('#'+mode,'aria-pressed')=='true'
        values=page.locator('.sched output').all_inner_texts()
        assert all(v=='Omni' if mode=='single' else v.endswith('°') for v in values)
    page.click('#example')
    assert page.evaluate('!play && current===8371 && probe===29')
    assert page.inner_text('#sinr')=='15.0 dB'
    assert page.locator('.sched output').all_inner_texts()==['210°','60°','150°']
    page.click('#local')
    assert page.inner_text('#sinr')=='3.7 dB'
    assert page.locator('.sched output').all_inner_texts()==['180°','60°','120°']
    page.click('#joint')
    page.select_option('#speed','.004')
    page.click('#reset')
    page.click('#toggle')
    page.wait_for_function('current>0')
    assert page.evaluate('rate===.004 && current<12')
    page.click('#toggle')
    page.locator('#seek').evaluate("el=>{el.value=19800;el.dispatchEvent(new Event('input'))}")
    assert page.evaluate('current')==19800
    assert not re.search('[\u0600-\u06ff]',page.content())
    page.goto(URL+'?slot=10000')
    page.select_option('#who','16')
    assert page.inner_text('#sinr')=='23.8 dB'
    assert page.locator('.sched output').all_inner_texts()==['0°','90°','240°']
    assert page.is_visible('#hint')
    page.screenshot(path=PHASE06 / 'demo/phase6.png')
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.set_viewport_size({'width':WIDTH,'height':HEIGHT})
    assert not errors,errors
    print('Passed all modes, angles, English UI, seek, pause, step, pin, speed and mobile layout.',flush=True)


def record(page):
    page.goto(URL+'?slot=0')
    page.evaluate("""() => {
        window.requestAnimationFrame=()=>0;
        play=true; time=0; rate=1; update();
        window.renderSlot = t => {time=t; draw(true)};
    }""")
    page.evaluate('document.fonts.ready')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','image2pipe',
         '-framerate',str(FPS),'-vcodec','mjpeg','-i','-','-c:v','libx264',
         '-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-movflags','+faststart',
         str(PHASE06 / 'demo/phase6.mp4')]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in range(FPS*20):
            if frame==FPS*4:
                page.evaluate('selectUser(29)')
            if frame==FPS*13:
                page.evaluate('selectUser(28)')
            page.evaluate('t => window.renderSlot(t)',frame*1000//FPS)
            process.stdin.write(page.screenshot(type='jpeg',quality=94))
            if frame % (FPS*5)==0:
                print('Encoded through second',frame//FPS,flush=True)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video encoding failed')
    print('Video frames and duration', imageio_ffmpeg.count_frames_and_secs(str(PHASE06 / 'demo/phase6.mp4')))


if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':WIDTH,'height':HEIGHT})
        check(page)
        if '--video' in sys.argv:
            record(page)
        browser.close()
