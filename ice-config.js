// Настройки соединения телефон ↔ пульт. STUN — первым, затем свой TURN (coturn).
// username / credential заполнить из ~/.config/secrets/turn.txt (user= / pass=). Пусто — TURN не используется.
window.MEME_TURN={urls:['turn:75.119.131.245:3478?transport=udp','turn:75.119.131.245:3478?transport=tcp'],username:'edith',credential:'r0g5AYojanuXIdRA9UQa'};
window.memeIce=function(){
  const s=[{urls:['stun:stun.l.google.com:19302','stun:stun1.l.google.com:19302']},{urls:'stun:stun.cloudflare.com:3478'}];
  const t=window.MEME_TURN;if(t&&t.username&&t.credential)s.push({urls:t.urls,username:t.username,credential:t.credential});
  const relay=new URLSearchParams(location.search).get('relay')==='1'; // для проверки: только через TURN
  return {iceServers:s,iceTransportPolicy:relay?'relay':'all'};
};
