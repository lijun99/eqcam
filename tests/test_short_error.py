"""The error of a camera in its flags keeps file names only (no local folders in the published survey and maps)"""
import subprocess

from eqcam.frames import short_error


def test_called_process_error_keeps_file_names():
    err = subprocess.CalledProcessError(1, ['ffmpeg', '-y', '-ss', '169.767', '-i',
                                            '/home/a/data1/videos/Events/E/labeled/022km_1015_cam.mp4',
                                            '-frames:v', '1', '/home/b/runs/E//run/cameras/1015/latest.jpg'])
    text = short_error(err)
    assert '/home' not in text and '/' not in text.replace('frames:v', '')
    assert text.startswith('CalledProcessError: ') and '022km_1015_cam.mp4' in text and 'latest.jpg' in text
    assert '169.767' in text


def test_os_error_keeps_file_name():
    try:
        open('/no/such/folder/video.mp4')
    except OSError as err:
        text = short_error(err)
    assert text == "FileNotFoundError: [Errno 2] No such file or directory: 'video.mp4'"
