import urllib.request

url = 'https://www.youtube.com/watch?v=2Tt3bJOkAf0'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
html = urllib.request.urlopen(req).read().decode('utf-8')

idx = html.find('"shortDescription":"')
if idx != -1:
    end = html.find('"', idx + 20)
    print("Description:", html[idx+20:end])
else:
    print("shortDescription not found")
