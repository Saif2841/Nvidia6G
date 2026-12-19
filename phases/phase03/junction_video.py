"""Check the offline interactive page and record deterministic frames in Edge."""
import re
import sys
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright
from phases.paths import PHASE03

WIDTH,HEIGHT,FPS=1600,900,24
URL=(PHASE03 / 'demo/junction_live.html').resolve().as_uri()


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
    page.click('.user:nth-child(9)')
    assert 'User 09' in page.inner_text('#route')
    page.click('#follow')
    assert page.evaluate('locked')==-1
    page.select_option('#speed','.004')
    page.click('#reset')
    page.click('#toggle')
    page.wait_for_function('current>0')
    assert page.evaluate('rate===.004 && current<12')
    page.click('#toggle')
    page.locator('#seek').evaluate("el=>{el.value=19800;el.dispatchEvent(new Event('input'))}")
    assert page.evaluate('current')==19800
    assert not re.search('[\u0600-\u06ff]',page.content())
    page.screenshot(path=PHASE03 / 'demo/junction_end.png')
    page.goto(URL+'?slot=6580')
    page.screenshot(path=PHASE03 / 'demo/junction_live.png')
    page.set_viewport_size({'width':390,'height':844})
    assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
    page.set_viewport_size({'width':WIDTH,'height':HEIGHT})
    assert not errors,errors
    print('Passed English UI, clock, seek, pause, step, pin, slow speed and mobile width checks.',flush=True)


def record(page):
    page.goto(URL+'?slot=0')
    page.evaluate("""() => {
        window.requestAnimationFrame=()=>0;
        play=true; time=0; rate=1; update();
        window.renderSlot = t => {time=t; draw(true)};
    }""")
    page.evaluate('document.fonts.ready')
    page.screenshot(path=PHASE03 / 'demo/junction_play.png')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','image2pipe',
         '-framerate',str(FPS),'-vcodec','mjpeg','-i','-','-c:v','libx264',
         '-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-movflags','+faststart',
         str(PHASE03 / 'demo/junction_live.mp4')]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in range(FPS*20):
            page.evaluate('t => window.renderSlot(t)',frame*1000//FPS)
            process.stdin.write(page.screenshot(type='jpeg',quality=94))
            if frame % (FPS*5)==0:
                print('Encoded through second',frame//FPS,flush=True)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video encoding failed')
    print('Video frames and duration', imageio_ffmpeg.count_frames_and_secs(str(PHASE03 / 'demo/junction_live.mp4')))


if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':WIDTH,'height':HEIGHT})
        check(page)
        if '--video' in sys.argv:
            record(page)
        browser.close()
