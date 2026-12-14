from .models import Base, UserProfile, GearProduct
from sqlalchemy import select
from decimal import Decimal
def _products():
    names=[('racket','Yonex','Astrox 99 Pro'),('racket','Yonex','Nanoflare 800'),('racket','Yonex','Arcsaber 11'),('racket','Yonex','Astrox 7'),('racket','Victor','Thruster Ryuga II'),('racket','Victor','Auraspeed 90K'),('racket','Victor','DriveX 9X'),('racket','Li-Ning','Axforce 100'),('racket','Li-Ning','Tectonic 9'),('racket','Li-Ning','Windstorm 78'),('racket','Li-Ning','Halbertec 8000'),('racket','Victor','Brave Sword 12'),('shoes','Yonex','Power Cushion 65Z3'),('shoes','Victor','A970 NitroLite'),('shoes','Li-Ning','Ranger Lite'),('shoes','Yonex','Eclipsion Z3'),('shoes','Victor','P9200'),('shuttlecock','Yonex','Aerosensa 50'),('shuttlecock','Victor','Master Ace'),('shuttlecock','Li-Ning','A+300'),('shuttlecock','Yonex','Mavis 350'),('string','Yonex','BG80'),('string','Victor','VBS-66N'),('string','Li-Ning','No.1 Boost')]
    return [GearProduct(product_id=f'p{i+1:02}',category=c,brand=b,name=n,price_cny=Decimal(str(89+i*37)),weight_spec='4U' if c=='racket' else 'N/A',recommended_level=('beginner' if i%3==0 else 'intermediate' if i%3==1 else 'advanced'),play_style_tags=['all_round','offensive'] if c=='racket' else [],highlights='Reliable badminton equipment',specs_json={},stock=20,rating=4.6) for i,(c,b,n) in enumerate(names)]
def init_db(engine=None):
    if engine is None:
        from .session import create_engine_from_url
        engine=create_engine_from_url('sqlite:///badminton.db')
    Base.metadata.create_all(engine)
    from .session import get_session_factory
    s=get_session_factory(engine)()
    try:
        if s.scalar(select(UserProfile).where(UserProfile.user_id=='default_user')) is None: s.add(UserProfile(user_id='default_user',nickname='Demo Player',skill_level='beginner',dominant_hand='right',play_style='all_round'))
        if s.scalar(select(GearProduct.product_id)) is None: s.add_all(_products())
        s.commit()
    finally: s.close()
    return engine
