cd ~
mkdir matterhorn
cd matterhorn
git init
git remote add origin https://ghproxy.com/https://github.com/AmperiaWang/Matterhorn.git
git pull origin main
sudo python3 setup.py develop