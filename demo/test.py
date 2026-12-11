class c1:
    def __init__(self):
        self.x = 111
        self.__y = 222

    def m1(self):
        return self.m2()

    def m2(self):
        return self.__y


class c2(c1):
    def m1(self):
        return self.m3()

    def m3(self):
        return super().m1()


class c3(c2):
    def __init__(self, xx):
        self.__y = xx
        super().__init__()

    def m1(self):
        return 333

    def m4(self, z):
        self.x = self.__y + z


o3 = c3(444)
breakpoint()
