"""Check the offline interactive page and record deterministic frames in Edge."""
import re
import sys
import subprocess

import imageio_ffmpeg
from playwright.sync_api import sync_playwright
from phases.paths import PHASE07

WIDTH,HEIGHT,FPS=1600,900,24
URL=(PHASE07 / 'demo/phase7.html').resolve().as_uri()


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
    for mode,k in [('su',3),('mrt',6),('mu',6)]:
        page.click('#'+mode)
        assert page.evaluate('current')==821
        assert page.locator('#beams path:visible').count()==k
        assert page.locator('button.stream:visible').count()==k
        assert page.locator('#links g').count()==k
        assert page.get_attribute('#'+mode,'aria-pressed')=='true'
    page.click('#example')
    assert page.evaluate('!play && current===0 && probe===8')
    assert page.inner_text('#sinr')=='48.4 dB'
    assert page.inner_text('#hint')=='6 / 6 decoded'
    page.click('#mrt')
    assert page.inner_text('#sinr')=='7.0 dB'
    page.click('#su')
    assert page.inner_text('#sinr')=='—'
    page.click('#mu')
    page.locator('button.stream').nth(1).click()
    assert page.evaluate('probe===17 && !play')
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
    page.select_option('#who','20')
    assert page.inner_text('#sinr')=='16.8 dB'
    assert page.locator('.stream output').all_inner_texts()==[
        'User 03','User 23','User 16','User 21','User 26','User 08']
    assert page.is_visible('#hint')
    page.screenshot(path=PHASE07 / 'demo/phase7.png')
    for width in (390,768,1024,1366):
        page.set_viewport_size({'width':width,'height':844})
        assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),width
    page.set_viewport_size({'width':WIDTH,'height':HEIGHT})
    assert not errors,errors
    print('Passed streams, modes, English UI, playback, selection, comparison and layout.',flush=True)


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
         str(PHASE07 / 'demo/phase7.mp4')]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    try:
        for frame in range(FPS*20):
            if frame==FPS*4:
                page.evaluate('selectUser(20)')
            if frame==FPS*13:
                page.evaluate('selectUser(7)')
            page.evaluate('t => window.renderSlot(t)',frame*1000//FPS)
            process.stdin.write(page.screenshot(type='jpeg',quality=94))
            if frame % (FPS*5)==0:
                print('Encoded through second',frame//FPS,flush=True)
    finally:
        process.stdin.close()
        if process.wait():
            raise RuntimeError('Video encoding failed')
    print('Video frames and duration', imageio_ffmpeg.count_frames_and_secs(str(PHASE07 / 'demo/phase7.mp4')))


if __name__=='__main__':
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel='msedge',headless=True)
        page=browser.new_page(viewport={'width':WIDTH,'height':HEIGHT})
        check(page)
        if '--video' in sys.argv:
            record(page)
        browser.close()
