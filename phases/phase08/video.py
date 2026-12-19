"""Check the offline interactive page and record deterministic frames in Edge."""
import re
import sys
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright
from phases.paths import PHASE08

WIDTH,HEIGHT,FPS=1600,900,24
URL=(PHASE08 / 'demo/phase8.html').resolve().as_uri()


def check(page):
    errors=[]
    page.on('pageerror',lambda exc: errors.append(str(exc)))
    page.set_default_timeout(60000)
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
    assert page.locator('.pin').count()==100 and page.locator('.sched').count()==3
    assert page.locator('.panel canvas').count()==3
    page.select_option('#who','99')
    assert page.evaluate('focus && probe===99')
    page.evaluate('seek(821)')
    for mode,k in [('pair',6),('mrt',24),('massive',24)]:
        page.click('#'+mode)
        assert page.inner_text('#load')==f'{k} users · {k//3} per site'
        assert page.evaluate('current')==821
        assert page.locator('#beams path:visible').count()==3
        assert page.locator('button.stream:visible').count()==k
        assert page.locator('#links g').count()==k
        assert page.get_attribute('#'+mode,'aria-pressed')=='true'
    page.click('[data-site="1"]')
    assert page.locator('#links g').count()==8
    assert page.locator('#beams path:visible').count()==1
    assert 'BS B' in page.inner_text('#serving')
    page.click('#example')
    assert page.evaluate('!play && current===0 && focus && site===-1')
    x=page.evaluate('probe')
    users=page.locator('.stream:visible').all_inner_texts()
    rzf=page.inner_text('#sinr')
    page.click('#mrt')
    assert page.locator('.stream:visible').all_inner_texts()==users
    assert page.evaluate('probe')==x
    print('Slot 1 comparison',x+1,rzf,page.inner_text('#sinr'),flush=True)
    page.click('#massive')
    page.locator('button.stream').first.click()
    assert page.evaluate('probe===65 && !play')
    assert page.inner_text('#sinr')=='37.7 dB'
    page.select_option('#who','-1')
    page.select_option('#speed','.004')
    page.click('#reset')
    page.click('#toggle')
    page.wait_for_function('current>0')
    assert page.evaluate('rate===.004 && current<12')
    page.click('#toggle')
    page.locator('#seek').evaluate("el=>{el.value=19800;el.dispatchEvent(new Event('input'))}")
    assert page.evaluate('current')==19800
    assert not re.search('[\u0600-\u06ff]',page.locator('body').inner_text())
    page.select_option('#speed','1')
    page.evaluate('seek(10000)')
    assert page.locator('.badge:visible').count()==24
    assert page.is_visible('#hint')
    page.screenshot(path=PHASE08 / 'demo/phase8.png')
    for width in (390,768,1024,1366):
        page.set_viewport_size({'width':width,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
        assert page.evaluate('Array.from(document.querySelectorAll(".sched")).every(e=>e.scrollWidth<=e.clientWidth+1)')
    page.set_viewport_size({'width':WIDTH,'height':HEIGHT})
    assert not errors,errors
    print('Passed modes, 100 pins, site focus, 64-port panels, playback, selection and layout.',flush=True)


def record(page):
    page.evaluate('''() => {seek(0);selectUser(-1);setMode(0);$('speed').value='1'}''')
    page.evaluate("""() => {
        window.requestAnimationFrame=()=>0;
        play=true; time=0; rate=1; update();
        window.renderSlot = t => {time=t; draw(true)};
    }""")
    page.evaluate('document.fonts.ready')
    cmd=[imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','image2pipe',
         '-framerate',str(FPS),'-vcodec','mjpeg','-i','-','-c:v','libx264',
         '-pix_fmt','yuv420p','-preset','veryfast','-crf','16','-movflags','+faststart',
         str(PHASE08 / 'demo/phase8.mp4')]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in range(FPS*20):
            if frame==FPS*5:
                page.evaluate('''document.querySelector('[data-site="1"]').click()''')
            if frame==FPS*9:
                page.evaluate('''document.querySelector('[data-site="-1"]').click()''')
            page.evaluate('t => window.renderSlot(t)',frame*1000//FPS)
            process.stdin.write(page.screenshot(type='jpeg',quality=94))
            if frame % (FPS*5)==0:
                print('Encoded through second',frame//FPS,flush=True)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video encoding failed')
    print('Video frames and duration', imageio_ffmpeg.count_frames_and_secs(str(PHASE08 / 'demo/phase8.mp4')))


if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':WIDTH,'height':HEIGHT})
        check(page)
        if '--video' in sys.argv:
            record(page)
        browser.close()
